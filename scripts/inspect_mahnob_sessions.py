"""Inventory session XML/BDF/video files without guessing stimulus markers or emotion ID mapping."""
import argparse,xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default="data/raw/mahnob");p.add_argument("--out",default="data/mahnob_session_inventory.csv");a=p.parse_args();root=Path(a.root);rows=[]
    for xml in sorted(root.rglob("session.xml")):
        x=ET.parse(xml).getroot()
        row={"session_xml":str(xml.relative_to(root)),"session_dir":str(xml.parent.relative_to(root))}
        row.update({f"xml_{k}":v for k,v in x.attrib.items()})
        for i,child in enumerate(x):
            if child.attrib:row.update({f"child_{i}_{child.tag}_{k}":v for k,v in child.attrib.items()})
        row["bdf_files"]=";".join(str(p.relative_to(root)) for p in xml.parent.glob("*.bdf"))
        row["video_files"]=";".join(str(p.relative_to(root)) for p in xml.parent.glob("*.avi"))
        rows.append(row)
    if not rows:raise FileNotFoundError("No session.xml files found")
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.out,index=False)
if __name__=="__main__":main()
