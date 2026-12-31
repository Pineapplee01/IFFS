"""Export the exact reference notebook cell on a host with RAR support, not row data."""
import subprocess,hashlib,json
from pathlib import Path

def extract():
    archive=Path('../references/GBDH-FS/GBDH-FS.rar')
    text=''.join(json.loads(subprocess.check_output(['tar','-xOf',str(archive),'GBDH-FS/code/GBDH-FS.ipynb']))['cells'][0]['source'])
    data=text.encode()
    if hashlib.sha256(data).hexdigest()!='dc03fd531e608a31aef7f8fe4e1fcdbe3cad591d7c05be48e77b24072769be45':
        raise ValueError('Reference notebook changed')
    path=Path('runs/fullref_src/GBDH.txt')
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if path.read_bytes()!=data: raise FileExistsError(path)
    else:path.write_bytes(data)

if __name__=='__main__':extract()
