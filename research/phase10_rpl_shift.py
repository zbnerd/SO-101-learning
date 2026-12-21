"""Summarize the frozen CPU sensor experiment. No private frames are used in the chart."""
from phase09_pitch_plots import plt,save,BLUE,ORANGE,TEAL,GRAY
from phase10_rpl_notebook import FIG,OUT,load


def plot():
    data=load(OUT/"domain/domain.json")
    keys=["real_train","base","visual","stress"]
    labels=["Real","Base","Visual DR","Stress"]
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.35),layout="constrained")
    for ax,(k,title) in zip(axes,[("brightness","Mean intensity"),("contrast","Intensity SD"),
                                 ("sharpness","Laplacian variance")]):
        ax.axvspan(data["real_train"][k][0],data["real_train"][k][2],color=TEAL,alpha=.10)
        for y,(group,color) in enumerate(zip(keys,[TEAL,GRAY,BLUE,ORANGE])):
            lo,median,hi=data[group][k]
            ax.plot([lo,hi],[y,y],lw=4,color=color,solid_capstyle="round")
            ax.plot(median,y,"o",color=color,mec="white",ms=9)
        ax.set_title(title)
        ax.set_yticks(range(4),labels)
        ax.set_ylim(3.5,-.5)
        ax.grid(axis="x",alpha=.16)
        ax.set_xlabel("5th percentile   /   median   /   95th percentile")
    fig.suptitle("Real overhead RGB (6,937 frames) and MuJoCo (16 scenes per setting)",weight="bold")
    save(fig,FIG/"sim2real_shift")


if __name__=="__main__":
    plot()
