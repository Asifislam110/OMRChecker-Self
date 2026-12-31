"""Synthetic offline controls; never route these helpers into the service."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
from osm_b3_identity import read_test, BookletPageReader
from osm_b3_profile import shift, refine, evaluate, match_print
from osm_reliability_fixtures import setup, inputs, raster, pymupdf
from src.reliable_omr.booklet.measurement import _samples, BLANKS
from osm_b3_prints import OLD


@pytest.fixture(scope="module")
def control():
    b = inputs("development")[0]
    art,pack,path = setup(b)
    with pymupdf.open(path) as pdf:
        yield b,art,pack,pdf


@pytest.mark.parametrize("n",[5,7,9,11,13,15])
def test_historical_kerning(control,n):
    b,art,_,pdf = control
    frame,old = read_test(BookletPageReader(),raster(pdf,n),b)
    assert [r.code for r in old.reasons]==["label_unverified"]
    assert frame.verify(art,b)<.5
    assert frame.read.identity.page_number==n
    assert min(frame.read.labels[1].glyph_margins)>=.10


def test_scope_and_missing_label(control):
    b,_,_,pdf = control
    reader = BookletPageReader()
    image = raster(pdf,5).copy()
    with pytest.raises(ValueError):
        read_test(reader,image,dict(b,testOnly=False))
    image[380:435,2040:2280] = 255
    assert read_test(reader,image,b)[0].read.identity is None


@pytest.mark.parametrize("dx,dy",[(0,0),(2,-1),(-1,2),(4,0)])
def test_peak_and_boundary(dx,dy):
    rng = np.random.default_rng(4)
    img = rng.integers(0,256,(70,70),dtype=np.uint8)
    x,y,score = shift(img,np.roll(img,(dy,dx),axis=(0,1)),(35,35))
    if dx==4:
        assert score<0
    else:
        assert np.hypot(x-dx,y-dy)<.01 and score>.98


@pytest.mark.parametrize("i",[0,1])
def test_ink_cannot_drive_fit(i):
    b = inputs("development")[i]
    art,pack,_ = setup(b)
    ref = cv2.imread(str(OLD/f"references/{BLANKS[art.template_id][0]}-3.png"),0)
    template = art.to_page_template(3)
    samples,_ = _samples(art,template,pack)
    gray = ref.copy()
    gray[1620:2320] = np.roll(gray[1620:2320],(1,2),axis=(0,1))
    _,before = refine(gray,ref,template,samples)
    assert all(e["accepted"] and e["proposed"]==[2,1] for e in before.values())
    for sample in samples.values():
        gray[sample.window.roi] = 0
    assert before==refine(gray,ref,template,samples)[1]
    assert match_print(gray,art.template_id)[1]["mode"]=="native"
    x,y = before[0]["check"][0]
    gray[y-20:y+21,x-20:x+21] = 255
    assert not refine(gray,ref,template,samples)[1][0]["accepted"]


def test_no_substituted_template(control):
    b,art,pack,pdf = control
    frame,_ = read_test(BookletPageReader(),raster(pdf,3),b)
    for issue,mask in [(dict(b,testOnly=False),pack),(b,None),(b,pack[:-1]),(b,pack)]:
        a = evaluate(frame,issue,mask,None)
        assert not a.groups and a.holds
