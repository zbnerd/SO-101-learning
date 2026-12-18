"""Re-execute the paired seed, encode and verify both videos plus one synchronized demo."""
import json
import cv2
from phase09_place_view import demo,write_movie,film
from phase09_place_task import h,rig
from phase09_withdraw_policy import Integrated


def record(run,seed):
    pair=[]
    rows=[]
    data={}
    with rig() as inputs:
        t,r,_,_=inputs
        for guard in (None,Integrated()):
            row,tape=run(inputs,seed,guard)
            rows.append(row)
            images=film(t,r,row,tape,True)
            for im in images:
                cv2.putText(im,"exit "+row["policy"],(411,24),cv2.FONT_HERSHEY_SIMPLEX,
                            .48,(170,230,120),1,cv2.LINE_AA)
            pair.append(images)
            if guard:
                assert row["physical"] and row["stable"]
                data["demo"]=demo(t,tape,row)
                data["continuous"]=write_movie("continuous",[film(t,r,row,tape)])
                h.write("replay_trace.csv",tape.frames)
    h.write("replay.csv",rows)
    data["comparison"]=write_movie("comparison",pair)
    (h.OUT/"media.json").write_text(json.dumps(data,indent=2))
