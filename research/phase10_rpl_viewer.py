"""Ubuntu. Read-only 9u replay linked to the Phase 10 supervision manifest."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import phase09_pitch_yviewer as y
from phase09_pitch_yviewer import pitch

DATA=pitch.ROOT/"results/phase10-rpl-v1"
FIG=pitch.ROOT/"figures/phase10/rpl"


def bank():
    labels=y.grouped(DATA/"paths","paths")
    tracks={}
    for job in ("episodes","bridge"):
        folder=DATA/job
        if not (folder/"trials.csv").exists():
            continue
        tables={name:y.grouped(folder,name) for name in y.TABLES}
        with ZipFile(FIG/job/"replay.zip") as z:
            for row in pitch.read(folder/"trials.csv"):
                name=row["track"]
                k=pitch.key(row)
                with np.load(BytesIO(z.read(name+".npz")),allow_pickle=False) as item:
                    d=dict(item)
                pitch.verify(row,d)
                assert k not in tracks
                tracks[k]=dict(d,job=job,meta=row,labels=labels[name],matches=[],audit_min=None,blind=[],detect=[],
                               **{key:table[name] for key,table in tables.items()})
    for (g,s,p),item in tracks.items():
        other=tracks[g,s,"G" if p=="A" else "A"]
        assert item["meta"]["initial"]==other["meta"]["initial"]
    return tracks


class Player(y.Player):
    @property
    def demo(self):
        return "12O8CQJDUDCCFTIWEGLVPHX"+"X`"*len(self.tracks)

    def key(self,k):
        if k in ("2","O"):
            self.compare("G" if self.policy=="A" or k=="2" else "A")
        else:
            super().key(k)

    def details(self):
        yield from super().details()
        if self.data["labels"]:
            rec,=self.data["labels"]
            yield f'{rec["result"]}  |  strict labels {rec["anchors"]}  |  {rec["physics"]} physics samples'

    def overlay(self):
        left,stats,helptext=super().overlay()
        return [(None,0,left[2].replace("9y REPLAY","10 REPLAY"),""),stats,
                (None,2,helptext[2].replace("1-7 A-G   O B/G","1 FSM  2 9y G   O switch")
                 .replace("9 HOME views   0 detector   ",""),"")]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--blocks",type=Path)
    cli.add_argument("--seed",type=int,default=4202003)
    cli.add_argument("--policy",choices=["A","G"],default="G")
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    tracks=bank()
    key,=[k for k in tracks if k[1:]==(args.seed,args.policy)]
    player=Player(tracks,*key)
    player.root=args.blocks
    print("paused",key,"recordings",len(tracks),flush=True)
    pitch.show(player,pitch.ASSETS,args.check,y.Display,"Phase 10 | Robot Policy Learning | paired supervision")


if __name__=="__main__":
    main()
