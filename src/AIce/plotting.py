import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.colors as cm
import matplotlib as mpl

import numpy as np
import pandas as pd
import cartopy.crs as ccrs

def PredAgainstTarget(target,pred,colorer,cmap='viridis',title='Predictions in Terms of Observations',
                      save=False, savepath='', lim=[],s=.1):
    """target,pred,colorer, are supposed to be arrays
    plots values of the target agaisnt the prediction colored by some scalar."""
    minn=np.min([np.min(pred),np.min(target)])
    maxx=np.max([np.max(pred),np.max(target)])
    norm=Normalize(np.min(colorer),np.max(colorer))
   
    plt.title(title)
    plt.ylabel(pred.name)
    plt.xlabel(target.name)
    if lim==[]:
        plt.xlim([minn,maxx])
        plt.ylim([minn,maxx])
    else:
        plt.xlim(lim)
        plt.ylim(lim)

    plt.scatter(target,pred,c=colorer,cmap=cmap, norm=norm, alpha=1,s=s)
    plt.plot(np.linspace(minn,maxx),np.linspace(minn,maxx),'k')
    plt.axhline(0,color='k')
    plt.axvline(0,color='k')
    plt.colorbar(label=f'{colorer.name}')
    if save==True:
        plt.savefig(savepath)
    plt.show()


def heatmap(ar1,ar2,binsize=1,units='', cmap='viridis', log_norm=True, lim=[], save=False, savepath='' ):
    """Plotting Functions that take two arrays (ar1, ar2) of same lenght and makes a heat map of one in terms of the other\n
    with pixel size = binsize.float, units=units.str, cmap.str, log_norm=True, save=False, savepath=''"""


    maxx=np.max(ar1)
    minn=np.min(ar1)
    n_bins=int(maxx/binsize)
    if lim == []:
        lim=[minn,maxx]
    
    print('binsize = ', maxx/n_bins)
    print('n bins = ', n_bins)



    if log_norm==True:
        norm=cm.LogNorm()
    else:
        norm=Normalize(0,maxx)


    plt.plot(np.arange(0,maxx),np.arange(0,maxx),'k',alpha=.5)
    plt.hist2d(ar1,ar2,n_bins,norm=norm, cmap=cmap)
    plt.xlim(lim)
    plt.ylim(lim)

    plt.ylabel(f'{ar2.name} {units}')
    plt.xlabel(f'{ar1.name} {units}')
    plt.title(f'Heatmap of {ar2.name} with respect to {ar1.name}\nwith binsizes of {binsize}')
    plt.colorbar(label='Number of points')
    if save==True:
        plt.savefig(savepath)
    plt.show()




def ResidualOnTheMap(data,pred='',target='buoynorm', vmin=-10,vmax=10):
    """Make sur to have ../data/latitude_EASE.csv same for lon, and write the target as a STRING"""
    # Load the EASE grid lat/lon (only needs to happen once)
    lat_grid = pd.read_csv('../data/latitude_EASE.csv', header=None).values
    lon_grid = pd.read_csv('../data/longitude_EASE.csv', header=None).values

    # Convert your x,y grid indices to lat/lon for each sample
    # (assumes data['x'], data['y'] are integer row/col indices into the grid)
    lats = lat_grid[data['y_EASE'].astype(int), data['x_EASE'].astype(int)]
    lons = lon_grid[data['y_EASE'].astype(int), data['x_EASE'].astype(int)]

    residual = data[target] - data[pred]
    norm = Normalize(vmin, vmax)
    cmap = 'coolwarm'

    fig, ax = plt.subplots(
        figsize=(8, 8),
        subplot_kw={'projection': ccrs.NorthPolarStereo()}
    )

    # Set a sensible Arctic extent — adjust bounds to your buoy region
    ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())

    sc = ax.scatter(
        lons, lats,
        c=residual, cmap=cmap, norm=norm,
        transform=ccrs.PlateCarree(),  # tells cartopy the data is in lon/lat, not the plot's projection
        s=.1, alpha=0.75
    )
    # Add map context
    ax.coastlines()
    # ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    # ax.add_feature(cfeature.OCEAN, facecolor='white', zorder=0)
    ax.gridlines(alpha=.5)#draw_labels=True, linewidth=0.3, alpha=0.5)

    plt.colorbar(sc, ax=ax, label='Residual (Target - Prediction) [cm/s]', shrink=0.7)
    #plt.title('Spatial distribution of velocity-norm residuals')
    plt.show()


def RecallPrecisionStatic(truth,pred,res=100,xmin=0,xmax=1):
    """Not sure how robust it is but could work"""
    scores =pred
    y_true= truth
    thresholds = np.linspace(0, 1, res+1) # Looking at predictions from 0,100%
    precisions = []
    recalls = []
    
    for t in thresholds:
        
        pred_static = scores >= t # retains the number of prediction with certainty above the t threshold

        tp = (pred_static & y_true).sum() # True positive (pred=true, y=true)
        fp = (pred_static & ~y_true).sum() # false positive (pred= true, y=false)
        fn = (~pred_static & y_true).sum() # false negative (pred = false, y=true)

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan # "of the things I called static, how many actually were?"
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan # "how many of the real statics did I find?"

        precisions.append(precision)
        recalls.append(recall)

    plt.plot(thresholds, precisions, label='precision')
    plt.plot(thresholds, recalls, label='recall')
    plt.xlabel('threshold')
    plt.xticks([x/10 for x in range(10) ])
    plt.xlim([xmin,xmax])
    plt.grid()
    plt.legend()
    plt.show()


def histogrammeur(data,target,modellist, lim=[0,25],cmap='viridis', n_bins=100, couleur_verite= "#C52C4684"):
    """Histogrammer plusieurs model en meme temps, needs to be more general, right now it was designed for a specific case"""
    norm=Normalize(0,len(modellist))
    n_bins=100
    cmap = mpl.colormaps['viridis']

    plt.hist(target,n_bins, histtype='bar', color=couleur_verite, label='La verite')
    for model in modellist:
        print(model)
        #print(model[:2].strip('i'))
        #number=int(model[:2].strip('i'))/10
        #c=cmap(number)
        plt.hist(data[model],n_bins, #color=c, 
                 histtype='step', alpha=.75,linewidth = 3 ,  label = model)
        #print(modelist[model])

    plt.legend()
    plt.xlim(lim)
    plt.legend()
    plt.show()