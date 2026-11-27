from hs.data import read_patient

TXT = """50001 2 4000
AV 50001_AV.hea 50001_AV.wav 50001_AV.tsv
MV 50001_MV_1.hea 50001_MV_1.wav 50001_MV_1.tsv
#Age: Child
#Sex: Female
#Height: 98.0
#Weight: nan
#Pregnancy status: False
#Murmur: Present
#Murmur locations: AV+MV
#Outcome: Abnormal
#Campaign: CC2015
"""


def test_read_patient(tmp_path):
    p = tmp_path / "50001.txt"
    p.write_text(TXT)
    r = read_patient(str(p))
    assert r["id"] == "50001" and r["rate"] == 4000
    assert [x["location"] for x in r["recordings"]] == ["AV", "MV"]
    assert r["recordings"][1]["wav"].endswith("50001_MV_1.wav")
    assert r["murmur"] == "Present" and r["outcome"] == "Abnormal"
    assert r["murmur_locations"] == ["AV", "MV"]
    assert r["height"] == 98.0 and r["weight"] != r["weight"]  # nan
