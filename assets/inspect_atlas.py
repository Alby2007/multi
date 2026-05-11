from PIL import Image
import zipfile, io, os

os.makedirs('atlas_preview', exist_ok=True)

files = {
    'Atlas.zip': ['terrain_atlas.png', 'base_out_atlas.png'],
    'Atlas2.zip': ['build_atlas.png', 'obj_misk_atlas.png'],
    'LPC_house_interior.zip': ['LPC_house_interior/interior.png'],
}

for zipname, pngs in files.items():
    with zipfile.ZipFile(zipname) as z:
        for png in pngs:
            data = z.read(png)
            img = Image.open(io.BytesIO(data))
            name = png.split('/')[-1]
            w, h = img.size
            img_scaled = img.resize((w*2, h*2), Image.NEAREST)
            img_scaled.save(f'atlas_preview/{name}')
            print(f'{name}: original {w}x{h}')
