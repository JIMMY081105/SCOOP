"""Local output and Windows resource guards for the published input audit."""
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path

CONTROL=Path(os.environ['SCOOP_PHASE15_ROOT']).resolve()


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.writing')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n','utf-8')
    os.replace(temporary,path)


def resources():
    class Power(ctypes.Structure):
        _fields_=[('ac',ctypes.c_ubyte),('flag',ctypes.c_ubyte),('percent',ctypes.c_ubyte),
                  ('reserved',ctypes.c_ubyte),('life',ctypes.c_uint32),('full',ctypes.c_uint32)]
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32),('total',ctypes.c_uint64),
                  ('available',ctypes.c_uint64),('page_total',ctypes.c_uint64),('page_available',ctypes.c_uint64),
                  ('virtual_total',ctypes.c_uint64),('virtual_available',ctypes.c_uint64),('extended',ctypes.c_uint64)]
    power,memory=Power(),Memory();memory.length=ctypes.sizeof(memory)
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power))
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return dict(ac_connected=power.ac==1,ac_raw=power.ac,battery_percent=power.percent,
                available_bytes=int(memory.available),free_gib=round(memory.available/2**30,3))


def update(message=None,step=None):
    with (CONTROL/'reproduction_progress.md').open('a',encoding='utf-8') as stream:
        stream.write(f'\n- {datetime.now(timezone.utc).isoformat()}: {step}; {message}\n')
