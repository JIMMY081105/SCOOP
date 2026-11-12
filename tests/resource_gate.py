"""Optional Windows resource admission used by the authorized local validation run."""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


def admit() -> None:
    """Admit each serial unit only with real AC and at least 1.5 GiB available."""
    if os.environ.get("SCOOP_ENFORCE_RESOURCE_GATES") != "1":
        return
    if os.name != "nt":
        raise RuntimeError(
            "This validation admission policy requires the Windows power API"
        )

    class Power(ctypes.Structure):
        _fields_ = [
            ("ac", ctypes.c_ubyte),
            ("flag", ctypes.c_ubyte),
            ("percent", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life", ctypes.c_uint32),
            ("full", ctypes.c_uint32),
        ]

    class Memory(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total", ctypes.c_uint64),
            ("available", ctypes.c_uint64),
            ("page_total", ctypes.c_uint64),
            ("page_available", ctypes.c_uint64),
            ("virtual_total", ctypes.c_uint64),
            ("virtual_available", ctypes.c_uint64),
            ("extended", ctypes.c_uint64),
        ]

    announced = False
    while True:
        power, memory = Power(), Memory()
        memory.length = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
            raise OSError("Cannot verify AC power")
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise OSError("Cannot verify available memory")
        if power.ac == 1 and memory.available >= 1.5 * 2**30:
            destination = os.environ.get("SCOOP_RESOURCE_LOG")
            if destination:
                with Path(destination).open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "utc": datetime.now(timezone.utc).isoformat(),
                                "AC": int(power.ac),
                                "available_bytes": int(memory.available),
                                "threshold_bytes": int(1.5 * 2**30),
                                "lane": "A",
                            }
                        )
                        + "\n"
                    )
            return
        if not announced:
            print("WAITING_FOR_RESOURCE_ADMISSION", flush=True)
            announced = True
        time.sleep(10)
