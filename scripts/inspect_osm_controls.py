"""Supplementary controls: existing School O1/O2 and new development header holds."""
import json
from pathlib import Path

import cv2
import pymupdf

from investigate_osm_glare import heatmap
from osm_reliability_fixtures import OUT, inputs, setup, raster
from src.reliable_omr.booklet.reader import BookletPageReader
from src.reliable_omr.booklet.registered import fingerprint
from src.reliable_omr.definition import load_sheet_definition
from src.reliable_omr.test_sheet import _draw_qr, cycling_answers, generate_canonical_test_sheet


def run():
    cv2.setNumThreads(1)
    folder = OUT/"controls"
    folder.mkdir(exist_ok=True)
    data = []
    for file in sorted((Path(__file__).resolve().parents[1]/"src/reliable_omr/definitions").glob("*.json")):
        definition = load_sheet_definition(file)
        for name, marks in (("blank", {}), ("cycling", cycling_answers(definition))):
            img = generate_canonical_test_sheet(definition, marks)
            if definition["qr"]["prefix"] == "O2:":
                _draw_qr(img, "O2:"+"A"*22+".b_-012", definition)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            d = heatmap(folder, file.stem+"-"+name, gray, definition=definition)
            data.append(dict(**d, source=fingerprint(gray), definition=definition["definition_id"],
                             limit=definition["quality"]["max_glare_fraction"]))
    (folder/"school.json").write_text(json.dumps(data, indent=1))
    reader = BookletPageReader()
    headers = []
    for split in ("development","calibration"):
        b = inputs(split)[0]
        art, _, path = setup(b)
        with pymupdf.open(path) as pdf:
            for n in (3,5,6,7,9,11,13,15):
                frame = reader.read_registered_page(raster(pdf, n))
                headers.append(dict(split=split, page=n, source=frame.source_sha256,
                                    reasons=[r.code for r in frame.read.reasons],
                                    labels=[vars(l) for l in frame.read.labels]))
                if frame.canonical is not None and n==5:
                    assert cv2.imwrite(str(folder/f"{split}-label.png"), frame.canonical[370:445,2030:2290])
    (folder/"labels.json").write_text(json.dumps(headers, indent=1))


if __name__=="__main__":
    run()
