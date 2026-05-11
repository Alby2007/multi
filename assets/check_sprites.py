import zipfile

for zf in ['Atlas.zip', 'Atlas2.zip', 'LPC_house_interior.zip']:
    print(f'\n=== {zf} ===')
    with zipfile.ZipFile(zf) as z:
        for name in z.namelist():
            print(f'  {name}')