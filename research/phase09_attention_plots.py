"""Plots from submitted Kaggle experiment tables only."""
from phase09_capability_plots import np,plt,rows,column,save


def main():
    fig,ax=plt.subplots(2,2,figsize=(12,7))
    for name in ("cnn","resnet","vit"):
        g=rows("patch_history",kind=name)
        line,=ax[0,0].plot(column(g,"epoch"),column(g,"validation"),label=name)
        ax[0,0].plot(column(g,"epoch"),column(g,"train"),ls="--",color=line.get_color())
    ax[0,0].set(title="Patch classification / dashed training",xlabel="Epoch",ylabel="Cross entropy")
    ax[0,0].legend()
    for i,name in enumerate(("depth","cnn","resnet","vit","hybrid")):
        g=rows("patch_accuracy",model=name)
        ax[0,1].bar(np.arange(3)+(i-2)*.17,
                    [float(x["known_accuracy"]) for x in g if x["split"] in ("test","variant","partial")],
                    width=.16,label=name)
    ax[0,1].set(xticks=np.arange(3),xticklabels=["Test","Variant","Partial"],ylim=(0,1.25),
                title="Correct / matched known proposals")
    ax[0,1].legend(ncol=3,fontsize=7)
    for name in ("vision","joints","tcp","both"):
        g=rows("temporal_history",kind=name)
        line,=ax[1,0].plot(column(g,"epoch"),column(g,"validation"),label=name)
        ax[1,0].plot(column(g,"epoch"),column(g,"train"),ls="--",color=line.get_color())
    ax[1,0].set(title="Forecast / dashed training",xlabel="Epoch",ylabel="Smooth L1")
    ax[1,0].legend()
    for name in ("hold","velocity","hybrid","vision","both"):
        vals=[np.sqrt(np.mean(column(rows("temporal",method=name,delay=j),"error_mm")**2)) for j in (1,2,3)]
        ax[1,1].plot([100,200,300],vals,"o-",label=name)
    ax[1,1].set(title="Pose forecast",xlabel="Nominal observation age (ms)",ylabel="XY RMSE (mm)")
    ax[1,1].legend(fontsize=8)
    save(fig,"attention.png")


if __name__=="__main__":
    main()
