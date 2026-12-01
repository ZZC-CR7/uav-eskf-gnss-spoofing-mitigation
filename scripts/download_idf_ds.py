# -*- coding: utf-8 -*-
"""Selective HTTP-Range downloader for the 16 clean Holybro Pixhawk 6X fixed-wing
UAV flight laps from the public IDF_DS benchmark on Zenodo
(DOI: 10.5281/zenodo.16992976, Universitat Politecnica de Valencia).

Downloads ONLY the required telemetry CSVs for the 8 training laps and 8 unseen
test laps (~120 MB total) directly from the remote 2.12 GB archive without
needing to fetch the entire zip file.
"""
import io
import pathlib
import urllib.request
import zipfile

ZIP_URL = "https://zenodo.org/api/records/16992976/files/Holybro%20Pixhawk.zip/content"
TARGET_LAPS = [1, 2, 3, 4, 20, 21, 40, 41, 50, 51, 60, 61, 70, 71, 80, 81]
REQUIRED_FILES = {
    "sensor_combined_0.csv",
    "vehicle_gps_position_0.csv",
    "vehicle_local_position_0.csv",
    "vehicle_attitude_0.csv",
    "vehicle_air_data_0.csv",
    "airspeed_0.csv",
    "airspeed_wind_0.csv",
}

OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "idf_pixhawk"


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file wrapper backed by HTTP Range requests."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Connecting to Zenodo IDF_DS archive ({ZIP_URL})...", flush=True)
    remote = HttpRangeFile(ZIP_URL)
    with zipfile.ZipFile(remote) as zf:
        # Index CSV members by lap folder prefix
        lap_folders = {}
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) >= 2 and parts[-1] in REQUIRED_FILES:
                folder = "/".join(parts[:-1])
                lap_folders.setdefault(folder, []).append(name)

        # Sort folders chronologically and pick exact 1-based lap indices
        ordered = sorted(lap_folders.keys())
        print(f"Discovered {len(ordered)} flight laps in remote archive.", flush=True)
        for lap_id in TARGET_LAPS:
            if lap_id > len(ordered):
                raise RuntimeError(f"Requested lap_{lap_id:03d} exceeds archive count {len(ordered)}")
            folder = ordered[lap_id - 1]
            dst = OUT_DIR / f"lap_{lap_id:03d}"
            dst.mkdir(parents=True, exist_ok=True)
            members = lap_folders[folder]
            for m in members:
                fname = m.split("/")[-1]
                out_path = dst / fname
                if out_path.exists() and out_path.stat().st_size > 0:
                    continue
                with zf.open(m) as src_f, open(out_path, "wb") as dst_f:
                    dst_f.write(src_f.read())
            print(f"  Extracted lap_{lap_id:03d} ({len(members)} CSVs) -> {dst}", flush=True)
    print("Done! Run `python src/run_real_pixhawk.py` to reproduce Experiment 7.", flush=True)


if __name__ == "__main__":
    main()
