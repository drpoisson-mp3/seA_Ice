import pandas as pd
import torch
import numpy as np
import xarray as xr
from torch.utils.data import TensorDataset,DataLoader


def getRMSE(Target,Outputs):
    """To get the RMSE over the entire testset"""
    return np.sqrt(np.mean((Target-Outputs)**2))

def torchRMSE(target,outputs):
    '''GPU and backprop Friendly. Calculates the RMSE between, the target and the model outputs'''
    return torch.sqrt(torch.mean((target-outputs)**2 +1e-18))

def Static0Danalysis(truth,pred,threshold=.95):
    """Returns the 0D analysis information for the Static model, and a mask where given a threshold the model predicts staticity (TRUE)\n
    Precision means of the things I called static/moving, how many actually were? and Recall means how many of the real static/moving did I find?\n
    Static Recall %, Moving Recall %, Static Precision %, Moving Precision %, Total Precision %"""
    zeroD={}
    mask = pred >= threshold# mask for 95% sure of staticity
    # datapd.loc[mask,'output']=True # reassign the values to True
    # datapd.loc[~mask, 'output']=False # or False

    pred= mask.astype(bool) # lol you can reassigne both in one go 

    # For denominator in percentages 
    total_cases=len(pred) 
    total_static=(truth.sum())
    total_moving= total_cases-total_static


    truestatic = (pred & truth).sum() # Where the mask predict Static
    truemoving = (~pred & ~truth).sum() # Where the mask predicts moves


    print("Precision means of the things I called static/moving, how many actually were?")
    print("Recall means how many of the real static/moving did I find?")
    print('Static Recall %', truestatic/total_static)
    print('Moving Recall %', truemoving/total_moving)
    print('Static Precision %', truestatic/mask.sum())
    print('Moving Precision %', truemoving/((~mask).sum()))
    print('Total Precision %', (truemoving+truestatic)/total_cases)
    zeroD['static_recall']=truestatic/total_static
    zeroD['moving_recall']=truemoving/total_moving
    zeroD['static_precision']=truestatic/mask.sum()
    zeroD['moving_precision']=truemoving/((~mask).sum())
    zeroD['total_precision']= (truemoving+truestatic)/total_cases
    return zeroD,pred

def OneD_analysis_cda_cdw(name,norm_pred_dimensional,norm_true_dimensional,angle,pred_angle,cda,cdw,ratio,prior):
    print(f'\n model: {name}')
    print(f'\n Prior: {prior}')

    print('\nRMSE (cm/s):')
    print('norm: ', np.sqrt(np.mean((norm_pred_dimensional - norm_true_dimensional)**2)), 'angle: ', getRMSE(Target=angle, Outputs=pred_angle))



    print('\nPredicted dimensional (cm/s):')
    print('min: ',np.min(norm_pred_dimensional),
        'avg: ',np.mean(norm_pred_dimensional),
        'max: ',np.max(norm_pred_dimensional))


    print('\nTrue dimensional (cm/s):')
    print('min: ',np.min(norm_true_dimensional),
        np.mean(norm_true_dimensional),
        np.max(norm_true_dimensional))


    print('\nPredicted Cd_A')
    print('min: ',np.min(cda), 'avg: ', np.average(cda), 'max: ', np.max(cda))

    print('\nPredicted Cd_W')
    print('min: ',np.min(cdw), 'avg: ', np.average(cdw), 'max: ', np.max(cdw))

    print('\nPredicted Ratio')
    print('min: ',np.min(ratio), 'avg: ', np.average(ratio), 'max: ', np.max(ratio))


def trainloader(filename, bs, inputlist, target, log1p=True, log1p_zscore=False, static_threshold=1e-3, 
                log1pwind=False, shuffle=True, dotcross=False, no_static=True,
                model_norm_angle=False, direct_angles=False,
                buoy_in_meter_second=False
                ):
    """For easy outputs: datapd,dataset,dataloader,means,stds,maxes,labels \n
    Function returning a training data (pd.dframe), dataset, dataloader, the means and stds and maxes, based on the filename containing
    the data, a selected batchsize = bs, an inputlist which could contain (case-sensitive, w/o what's in between the brackets):\n
     x/y_ease, \n
    bath (bathymetry)\n
    sin/cos (of the year), \n
    u/v_ERA5,\n
    windnorm,\n
    sic_CDR',\n
    h_piomas,\n
    d2cwind\n

        
    Target can be (for now) again case-sensitive: \n
    norm_and_angle\n
    u/v \n
    buoynorm (precise log1p for proper normalization)\n
    static\n
    u/v_and_angle\n
    norm_and_angle\n

    The year/month/day and id_buoy are consistently removed from the datasets.
    """

    # opening the csv
    ds=pd.read_csv(filename)
    if buoy_in_meter_second==True:
        ds['u_buoy']/=100
        ds['v_buoy']/=100
    means={}
    stds={}
    maxes={}


    # STARTING WITH TARGET

    # BUOYNORMS
    if 'buoynorm'==target:
        buoynorm=np.sqrt(ds['u_buoy']**2+ds['v_buoy']**2)
        if log1p==True:
            #log1p Normalization
            buoynormed=np.log1p(buoynorm)
            targeted=buoynormed.to_frame(name='buoynorm')
            print('Target is buoynorm normalized by log1p')
        
        elif log1p_zscore==True:
            # LOG1P
            buoynormed=np.log1p(buoynorm)
            #z-score normalization
            means['buoynorm']=buoynormed.mean()
            stds['buoynorm']=buoynormed.std()
            buoynormed=(buoynormed-buoynormed.mean())/buoynormed.std()
            print('Target is buoynorm normalized by Log1P then Z-Score')
            targeted=buoynormed.to_frame(name='buoynorm')
        
        else:
            #z-score normalization
            means['buoynorm']=buoynormed.mean()
            stds['buoynorm']=buoynormed.std()
            buoynormed=(buoynormed-buoynormed.mean())/buoynormed.std()
            print('Target is buoynorm normalized by z-score')
            targeted=buoynormed.to_frame(name='buoynorm')
        
    #STATICITY
    elif 'static'==target:
        u0=np.abs(ds['u_buoy'])<=static_threshold
        v0=np.abs(ds['v_buoy'])<=static_threshold
        nospeed=u0*v0
        targeted=nospeed.to_frame(name='static')
        print(f'Target is Staticity with threshold {static_threshold}')
    
    
    # u/v_buoy
    elif 'u/v'==target:
        uv=['u_buoy','v_buoy']

        for label in uv:
            means[label]=ds[label].mean()
            stds[label]=ds[label].std()
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()

        targeted = pd.DataFrame([ds['u_buoy'],ds['v_buoy']]).T# had to reshape from u,v x rows to rows x u,v
        print('Target is u/v components of the wind normalized by z-score')
    
    elif 'angle'==target:
        """Lets get the angles going"""
        epsilon=1e-10

        dot = ds['u_ERA5']*ds['u_buoy'] + ds['v_ERA5']*ds['v_buoy']
        cross = ds['u_ERA5']*ds['v_buoy'] - ds['v_ERA5']*ds['u_buoy']

        angles_signed = (np.arctan2(cross, dot))

        targeted = angles_signed.to_frame(name='angle')

        if no_static == True:
            targeted = targeted.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            ds=ds.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            print('static cases removed for training')
        else:
            print('static cases kept for training')

        if dotcross==True:
            ds['dot']=dot
            ds['cross']=cross
            inputlist.append('cross')
            inputlist.append('dot')
            print('dot and cross product of the wind kept in the pd.dataframe')
        print('allright angles')

    elif 'norm_and_angle'==target:
        #ANGLE
        epsilon=1e-10
        
        dot = ds['u_ERA5']*ds['u_buoy'] + ds['v_ERA5']*ds['v_buoy']
        cross = ds['u_ERA5']*ds['v_buoy'] - ds['v_ERA5']*ds['u_buoy']

        angles_signed = (np.arctan2(cross, dot))

        if no_static == True:
            angles_signed = angles_signed.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            ds=ds.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            print('static cases removed for training')
        else:
            print('static cases kept for training')

        if dotcross==True:
            ds['dot']=dot
            ds['cross']=cross
            inputlist.append('cross')
            inputlist.append('dot')
            print('dot and cross product of the wind kept in the pd.dataframe')
        print('allright angles')

        #NORM
        buoynorm=np.sqrt(ds['u_buoy']**2+ds['v_buoy']**2)
        
        if log1p==True:
            #log1p Normalization
            buoynormed=np.log1p(buoynorm)
            print('Buoynorm normalized by log1p')
        
        elif log1p_zscore==True:
            # LOG1P
            buoynormed=np.log1p(buoynorm)
            #z-score normalization
            means['buoynorm']=buoynormed.mean()
            stds['buoynorm']=buoynormed.std()
            buoynormed=(buoynormed-buoynormed.mean())/buoynormed.std()
            print('Target is buoynorm normalized by Log1P then Z-Score')
            targeted=buoynorm.to_frame(name='buoynorm')
        
        else:
            #z-score normalization
            means['buoynorm']=buoynorm.mean()
            stds['buoynorm']=buoynorm.std()
            buoynormed=(buoynorm-buoynorm.mean())/buoynorm.std()
            print('Target is buoynorm normalized by z-score')
            targeted=buoynormed.to_frame(name='buoynorm')
            
        # Creating the target
        if model_norm_angle==True:
            norm=buoynormed.to_frame(name='buoynorm')
            if direct_angles==True:
                print('Building the target in form [norm, angle] ')
                angles=angles_signed.to_frame(name='angle')
                targeted=pd.concat([norm,angles], axis=1)
            else:
                print('Building the target in form [norm,cos,sin] ')
                cos=np.cos(angles_signed).to_frame(name='cos_angle')
                sin=np.sin(angles_signed).to_frame(name='sin_angle')
                targeted=pd.concat([norm,cos,sin],axis=1)
        else:
            print('wdym boolean is not True or False')
    elif 'u/v_and_angle'==target:
        #ANGLE
        epsilon=1e-10
        
        dot = ds['u_ERA5']*ds['u_buoy'] + ds['v_ERA5']*ds['v_buoy']
        cross = ds['u_ERA5']*ds['v_buoy'] - ds['v_ERA5']*ds['u_buoy']

        angles_signed = (np.arctan2(cross, dot))

        if no_static == True:
            angles_signed = angles_signed.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            ds=ds.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            print('static cases removed for training')
        else:
            print('static cases kept for training')

        if dotcross==True:
            ds['dot']=dot
            ds['cross']=cross
            inputlist.append('cross')
            inputlist.append('dot')
            print('dot and cross product of the wind kept in the pd.dataframe')
        print('allright angles')

        #u/v
        uv=['u_buoy','v_buoy']

        for label in uv:
            means[label]=ds[label].mean()
            stds[label]=ds[label].std()
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()
            print(f'{label} has been z-scored normalized')

        
        # Creating the target

        u=ds['u_buoy'].to_frame(name='u_buoy')
        v=ds['v_buoy'].to_frame(name='v_buoy')
        if direct_angles==True:
            print('Building the target in form [u,v,angles] ')
            angles=angles_signed.to_frame(name='angle')
            targeted=pd.concat([u,v,angles], axis=1)
        else:
            print('Building the target in form [u,v,cos,sin] ')
            cos=np.cos(angles_signed).to_frame(name='cos_angle')
            sin=np.sin(angles_signed).to_frame(name='sin_angle')
            targeted=pd.concat([u,v,cos,sin],axis=1)

    else:
        print('Please specify a valid target ( buoynorm, u/v, static, angle)')
        print(targettensor)



    #######################################################################################
    # THE INPUTS FOR THE MODEL

    
    #time of the year
    if 'sin' in inputlist:
        #ADDING THE COS AND SIN OF THE YEAR
        ds['sin']=np.sin(ds['doy']*(2*np.pi/364))
        ds['cos']=np.cos(ds['doy']*(2*np.pi/364))
        print('Sin and Cos added')
    # POSITIONS
  
    # bathymetry
    if 'bath' in inputlist:
        bath= pd.read_csv('../data/bathymetry_EASE.csv', header=None).values
        ds['bath']= bath[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]

        max_bath=np.max(np.abs(ds['bath']))
        ds['bath']=ds['bath']/max_bath
        maxes['bath']=max_bath
        print('Bathymetry (bath) normalized by maximum')
    

    
    
    # WIND
    #norm
    if 'windnorm' in inputlist:
        ds['windnorm']=np.sqrt(ds['u_ERA5']**2+ds['v_ERA5']**2)
        if log1pwind==True:
            #log1p Normalization
            ds['windnorm']=np.log1p(ds['windnorm'])

            print('Windnorm normalized by log1p')
        
        elif log1pwind==False:
            #z-score normalization
            means['windnorm']=ds['windnorm'].mean()
            stds['windnorm']=ds['windnorm'].std()
            ds['windnorm']=(ds['windnorm']-ds['windnorm'].mean())/ds['windnorm'].std()
  
            print('Windnorm normalized by z-score')
        else:
            print('wdym boolean is not True or False')

    #u/v
    if 'u_ERA5' in inputlist:
        uv=['u_ERA5','v_ERA5']

        for label in uv:
            means[label]=ds[label].mean()
            stds[label]=ds[label].std()
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()
        print('Wind components (u/v_ERA5) normalized by z-score')

    if 'ssh_uw' in inputlist:
        currents = xr.open_dataset('../data/current/ssh_currents.nc')
        uvw=['ssh_uw','ssh_vw']

        uw=currents['ssh_uw'].values
        vw=currents['ssh_vw'].values

        ds['ssh_uw']=uw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        ds['ssh_vw']=vw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]

        if ds['ssh_uw'].isna().any()==True or ds['ssh_vw'].isna().any()==True:
            n_before = len(ds)
            
            mask = ds[['ssh_uw', 'ssh_vw']].notna().all(axis=1)   # True where both are valid

            ds      = ds[mask].reset_index(drop=True)
            targeted = targeted[mask.values].reset_index(drop=True) 
            print(f'Removed {n_before - len(ds)} rows ({100*(n_before-len(ds))/n_before:.1f}%)')

        for label in uvw:
            means[label]=ds[label].mean()
            stds[label]=ds[label].std()
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()

        print('SSH-Currents loaded as components, normalized by z-score')

    if 'res_uw' in inputlist:
        currents = xr.open_dataset('../data/current/res_currents.nc')
    
        uw=currents['res_uw'].values
        vw=currents['res_vw'].values
        ds['res_uw']=uw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        ds['res_vw']=vw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        uvw=['res_uw','res_vw']
        for label in uvw:
            means[label]=ds[label].mean()
            stds[label]=ds[label].std()
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()

        print('Residual-Currents loaded as components, normalized by z-score')

    # D2C
    if 'd2cwind' in inputlist:
        d2cwind= ds.pop('d2cwind')
        ds['d2cwind']=d2cwind
        if ds['d2cwind'].isna().any()==True:
            unbounded = ds['d2cwind'].isna()
            ds['d2cwind_unbounded'] = unbounded.astype(float)
            ds['d2cwind'] = ds['d2cwind'].fillna(ds['d2cwind'].mean())       # I feel like most go over but would hit the coast sometime soon since they are in the fram strait pointing toward Norway?

            if 'd2c_unbounded' not in inputlist:
                    inputlist.append('d2cwind_unbounded') 
                    print('Unbounded d2cwind added to the inputlist')


        maxes['d2cwind'] = ds['d2cwind'].max()          # max over finite values only
        ds['d2cwind'] = ds['d2cwind'] / maxes['d2cwind']
        print('d2cwind normalized by maxes')

    #x/y_ease
    if 'x_EASE' in inputlist:
        # simply divide by max normalization
        max_x=np.max(np.abs(ds['x_EASE']))
        max_y =np.max(np.abs(ds['y_EASE']))
        maxes['x_EASE']= max_x
        maxes['y_EASE']= max_y

        ds['x_EASE']=ds['x_EASE']/max_x
        ds['y_EASE']=ds['y_EASE']/max_y
        print('x/y (x_EASE, y_EASE) normalized by maximum')

    #Nothing to do with 'sic_CDR', 'h_piomas'


    for i in ds.columns:
        if i not in inputlist:
            ds=ds.drop(i,axis=1)
    
    labels=[targeted.columns,ds.columns]


    
    
    datapd=pd.concat((targeted,ds), axis=1)
    inputtensor=torch.tensor(ds.values, dtype=torch.float32)
    targettensor=torch.tensor(targeted.values, dtype=torch.float32)
    dataset=TensorDataset(targettensor,inputtensor)
    dataloader=DataLoader(dataset,batch_size=bs,shuffle=shuffle)

    return datapd,dataset,dataloader,means,stds,maxes,labels


def testloader(filename, inputlist, target,bs=0, means={}, stds={}, maxes={}, mean_d2cwind=-1,
               trainingset_loaded=True, training_file='', log1p=True, static_threshold=1e-3, 
               log1pwind=False, shuffle=True, dotcross =False, no_static=True,
               model_norm_angle=False, direct_angles =False,
               buoy_in_meter_second=False
               ):
    """For easy outputs: datapd,dataset,dataloader,means,stds,maxes,labels \n
    Function returning a test data (pd.dframe), dataset, dataloader (using bs or if bs==0-> bs=len(testset)
    based on the filename containing
    the data and uses all available data,\n
    IMPORTANTLY IT USES THE MEAN, STDS and MAXES from the training set\n
    if NO MEANS/STDS/MAXES provided, it opens training_file and calculates the above\n
    an inputlist which contains the same inputs models trained on\n
    x/y_ease, \n
    bath (bathymetry)\n
    sin/cos (of the year), \n
    u/v_ERA5,\n
    windnorm,\n
    sic_CDR',\n
    h_piomas,\n
    d2cwind\n

    Target can be (for now) again case-sensitive: \n
    u/v \n
    buoynorm (precise log1p for proper normalization)\n
    static\n


    The year/month/day and id_buoy are consistently removed from the datasets.
    """
    if trainingset_loaded==False:
        #########################################################################################################################################33
        # to get the means and stds
        trainpd=pd.read_csv(training_file)
        # adding the norms
        if buoy_in_meter_second==True:
            trainpd['u_buoy']/=100
            trainpd['v_buoy']/=100
        trainpd['windnorm']=np.sqrt(trainpd['u_ERA5']**2+trainpd['v_ERA5']**2)
        trainpd['buoynorm']=np.sqrt(trainpd['u_buoy']**2+trainpd['v_buoy']**2)

        # for the speeds, we substract the mean and divide by the standard deviation to get some cleaner distribution
        speeds=['u_buoy', 'v_buoy', 'u_ERA5', 'v_ERA5','windnorm']

        means={}
        stds={}
        for label in speeds:
            means[label]=trainpd[label].mean()
            stds[label]=trainpd[label].std()
            trainpd[label]=(trainpd[label]-trainpd[label].mean())/trainpd[label].std()

        #For the Bathymetry we divide by the max as well (is actually a min)
        bath= pd.read_csv('../data/bathymetry_EASE.csv',header=None).values
        trainpd['bath']= bath[trainpd['y_EASE'].astype(int),trainpd['x_EASE'].astype(int)]
        max_bathy=np.max(np.abs(trainpd['bath']))

        # For the x,y, we simply divide by the max?
        max_x=np.max(np.abs(trainpd['x_EASE']))
        max_y =np.max(np.abs(trainpd['y_EASE']))

        maxes={
            'bath':max_bathy,
            'x_EASE': max_x,
            'y_EASE': max_y
            
        }


        if 'd2cwind' in trainpd.columns:
            max_d2cwind=trainpd['d2cwind'].max()
            maxes['d2cwind']=max_d2cwind
            mean_d2cwind=trainpd['d2cwind'].mean()

    # opening the csv
    ds=pd.read_csv(filename)
    if buoy_in_meter_second==True:
        ds['u_buoy']/=100
        ds['v_buoy']/=100

    if bs==0:
        bs=len(ds)
        print('Bath size is the full test set')

    # STARTING WITH TARGET
    # SAME AS TRAIN EXECPT FOR THE MEANS AND STDS 

    # BUOYNORMS
    if 'buoynorm'==target:
        buoynorm=np.sqrt(ds['u_buoy']**2+ds['v_buoy']**2)
        if log1p==True:
            #log1p Normalization
            buoynorm=np.log1p(buoynorm)
            targeted=buoynorm.to_frame(name='buoynorm')
            print('Target is buoynorm normalized by log1p')
        
        elif log1p==False:
            #z-score normalization
            buoynorm=(buoynorm-means['buoynorm'])/stds['buoynorm']
            print('Target is buoynorm normalized by z-score')
            targeted=buoynorm.to_frame(name='buoynorm')
        
        else:
            print('wdym boolean is not True or False')
        
    #STATICITY
    elif 'static'==target:
        u0=np.abs(ds['u_buoy'])<=static_threshold
        v0=np.abs(ds['v_buoy'])<=static_threshold
        nospeed=u0*v0
        targeted=nospeed.to_frame(name='static')
        print(f'Target is Staticity with threshold {static_threshold}')
    
    
    # u/v_buoy
    elif 'u/v'==target:
        uv=['u_buoy','v_buoy']

        for label in uv:
            ds[label]=(ds[label]-means[label])/stds[label]

        targeted = pd.DataFrame([ds['u_buoy'],ds['v_buoy']]).T# had to reshape from u,v x rows to rows x u,v
        print('Target is u/v components of the wind normalized by z-score')
    
    elif 'angle'==target:
        """Lets get the angles going"""

        dot = ds['u_ERA5']*ds['u_buoy'] + ds['v_ERA5']*ds['v_buoy']
        cross = ds['u_ERA5']*ds['v_buoy'] - ds['v_ERA5']*ds['u_buoy']

        angles_signed = (np.arctan2(cross, dot))

        targeted = angles_signed.to_frame(name='angle')

        if no_static == True:
            targeted = targeted.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            ds=ds.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            print('static cases removed for testing')
        else:
            print('static cases kept for testing')

        
        if dotcross==True:
            ds['dot']=dot
            ds['cross']=cross
            inputlist.append('cross')
            inputlist.append('dot')
            print('dot and cross product of the wind kept in the pd.dataframe')
        

    elif 'norm_and_angle'==target:
        #ANGLE
        epsilon=1e-10
        
        dot = ds['u_ERA5']*ds['u_buoy'] + ds['v_ERA5']*ds['v_buoy']
        cross = ds['u_ERA5']*ds['v_buoy'] - ds['v_ERA5']*ds['u_buoy']

        angles_signed = (np.arctan2(cross, dot))

        if no_static == True:
            angles_signed = angles_signed.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            ds=ds.loc[ds['u_buoy']!=0].loc[ds['v_buoy']!=0]
            print('static cases removed for training')
        else:
            print('static cases kept for training')

        if dotcross==True:
            ds['dot']=dot
            ds['cross']=cross
            inputlist.append('cross')
            inputlist.append('dot')
            print('dot and cross product of the wind kept in the pd.dataframe')
        print('allright angles')

        #NORM
        buoynorm=np.sqrt(ds['u_buoy']**2+ds['v_buoy']**2)
        
        if log1p==True:
            #log1p Normalization
            buoynormed=np.log1p(buoynorm)
            print('Buoynorm normalized by log1p')
        
        elif log1p==False:
            #z-score normalization
            means['buoynorm']=buoynorm.mean()
            stds['buoynorm']=buoynorm.std()
            buoynormed=(buoynorm-buoynorm.mean())/buoynorm.std()
            print('Buoynorm normalized by z-score')

        # Creating the target
        if model_norm_angle==True:
            norm=buoynormed.to_frame(name='buoynorm')
            if direct_angles==True:
                print('Building the target in form [norm, angle] ')
                angles=angles_signed.to_frame(name='angle')
                targeted=pd.concat([norm,angles], axis=1)
            else:
                print('Building the target in form [norm,cos,sin] ')
                cos=np.cos(angles_signed).to_frame(name='cos_angle')
                sin=np.sin(angles_signed).to_frame(name='sin_angle')
                targeted=pd.concat([norm,cos,sin],axis=1)
        else:
            print('wdym boolean is not True or False')

    else:
        print('Please specify a valid target ( buoynorm, u/v, static, angle)')
        print(targettensor)


    ##### INPUTS ###################################################################################
    #time of the year
    if 'sin' in inputlist:
        if 'sin' not in ds.columns:
            #ADDING THE COS AND SIN OF THE YEAR
            ds['sin']=np.sin(ds['doy']*(2*np.pi/364))
            ds['cos']=np.cos(ds['doy']*(2*np.pi/364))
            print('Sin and Cos added')

    # POSITIONS
  
    # bathymetry
    if 'bath' in inputlist:
        bath= pd.read_csv('../data/bathymetry_EASE.csv',header=None).values
        ds['bath']= bath[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]

        ds['bath']=ds['bath']/maxes['bath']
        print('Bathymetry (bath) normalized by maximum')

    # WIND
    #norm
    if 'windnorm' in inputlist:
        ds['windnorm']=np.sqrt(ds['u_ERA5']**2+ds['v_ERA5']**2)
        if log1pwind==True:
            #log1p Normalization
            ds['windnorm']=np.log1p(ds['windnorm'])

            print('Windnorm normalized by log1p')
        
        elif log1pwind==False:
            #z-score normalization
            ds['windnorm']=(ds['windnorm']-means['windnorm'])/stds['windnorm']
  
            print('Windnorm normalized by z-score')
        else:
            print('wdym boolean is not True or False')

    #u/v
    if 'u_ERA5' in inputlist:
        uv=['u_ERA5','v_ERA5']

        for label in uv:

            ds[label]=(ds[label]-means[label])/stds[label]
        print('Wind components (u/v_ERA5) normalized by z-score')

    if 'ssh_uw' in inputlist:
        currents = xr.open_dataset('../data/current/ssh_currents.nc')
        uvw=['ssh_uw','ssh_vw']

        uw=currents['ssh_uw'].values
        vw=currents['ssh_vw'].values

        ds['ssh_uw']=uw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        ds['ssh_vw']=vw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]

        if ds['ssh_uw'].isna().any()==True or ds['ssh_vw'].isna().any()==True:
            n_before = len(ds)
            
            mask = ds[['ssh_uw', 'ssh_vw']].notna().all(axis=1)   # True where both are valid

            ds      = ds[mask].reset_index(drop=True)
            targeted = targeted[mask.values].reset_index(drop=True) 
            print(f'Removed {n_before - len(ds)} rows ({100*(n_before-len(ds))/n_before:.1f}%)')

        for label in uvw:
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()

        print('SSH-Currents loaded as components, normalized by z-score')

    if 'res_uw' in inputlist:
        currents = xr.open_dataset('../data/current/res_currents.nc')
    
        uw=currents['res_uw'].values
        vw=currents['res_vw'].values
        ds['res_uw']=uw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        ds['res_vw']=vw[ds['y_EASE'].astype(int),ds['x_EASE'].astype(int)]
        uvw=['res_uw','res_vw']
        for label in uvw:
            ds[label]=(ds[label]-ds[label].mean())/ds[label].std()

        print('Residual-Currents loaded as components, normalized by z-score')

    # D2C
    if 'd2cwind' in inputlist:
        d2cwind= ds.pop('d2cwind')
        ds['d2cwind']=d2cwind
        if ds['d2cwind'].isna().any()==True:
            unbounded = ds['d2cwind'].isna()
            ds['d2cwind_unbounded'] = unbounded.astype(float)
            ds['d2cwind'] = ds['d2cwind'].fillna(ds['d2cwind'].mean())       # I feel like most go over but would hit the coast sometime soon since they are in the fram strait pointing toward Norway?

            if 'd2c_unbounded' not in inputlist:
                    inputlist.append('d2cwind_unbounded') 
                    print('Unbounded d2cwind added to the inputlist')
         # max over finite values only
        ds['d2cwind'] = ds['d2cwind'] / maxes['d2cwind']
        print('d2cwind normalized by maxes')

    if 'x_EASE' in inputlist:
        # simply divide by max normalization
        max_x=np.max(np.abs(ds['x_EASE']))
        max_y =np.max(np.abs(ds['y_EASE']))

        ds['x_EASE']=ds['x_EASE']/max_x
        ds['y_EASE']=ds['y_EASE']/max_y
        print('x/y (x_EASE, y_EASE) normalized by maximum')


    for i in ds.columns:
        if i not in inputlist:
            ds=ds.drop(i,axis=1)

    labels=[targeted.columns,ds.columns]



    datapd=pd.concat((targeted,ds), axis=1)
    inputtensor=torch.tensor(ds.values, dtype=torch.float32)
    targettensor=torch.tensor(targeted.values, dtype=torch.float32)
    dataset=TensorDataset(targettensor,inputtensor)
    dataloader=DataLoader(dataset,batch_size=bs,shuffle=shuffle)

    return datapd,dataset,dataloader,means,stds,maxes,labels

def redim(datapd,means,stds,maxes, log1p=True):
    """Redimensionalize the data, there could still be some mistakes
    DOES NOT INCLUDE THE WINDNORM BY LOG1P"""
    for label in datapd.columns:
        if label in means.keys():
            datapd[label]=datapd[label]*stds[label]+means[label]
            print(label, 'Mean: ', means[label], 'Stds: ', stds[label])
            print(label, 'has been z-scored')
        if label in maxes.keys():
            datapd[label]*=maxes[label]
            print(label, 'has been multiplide by its max')
        if label =='buoynorm':
            datapd[label]=np.expm1(datapd[label])
            print('buoynorm has been expm1')
    return datapd

    
def get_output(datapd,weight_path, model, trainpd,  device='cuda',name=''):
    """USE NON DIMENSIONAL DATAPD, i.e. what the model trained on"""
    txt_path=weight_path[:-3]
    txt_path+='.txt'

    with open(txt_path, 'r') as f:
        text=f.readlines()
        # print(text)
        splits=text[2].split(':')
        # print(splits)
        lst=splits[1].strip()
        lst=lst.strip('[]').strip()
        lst=lst.split(',')
        lst=[x.strip()[1:-1] for x in lst]
    print(lst)

    mlp256= model(len(lst)).to(device)

    mlp256.load_state_dict(torch.load(weight_path, weights_only=True))# loads the weights onto the model
    mlp256.eval()  # if you're doing inference, not continuing training
    # INFERENCE
    inputs=datapd[lst]
    norm,cos,sin=mlp256(torch.tensor(inputs.values, dtype= torch.float32).to(device))#.to('cpu')# runs the data into the model 
    
    # THIS IS TERRIBLE
    if name =='SUPERNorms_and_Angles_Inputs_SUPERRes_and_D2C_1000E':
        name='SUPERRes_and_D2C_1000E'
    if name=='20E':
        name='Auw+ua_res_d2c_20E'
    if name=='full_20E':
        name='Auw+ua_full_20E'
    if name == 'BasicAuw+ua_20E':
        name ='Auw+ua_Basic_20E'

    # RECONSTRUCTING UI
    if name=='Auw+ua_res_d2c_20E' or name == 'Auw+ua_full_20E' or name == 'BasicAuw+ua_20E' or name =='Auw+ua_Basic_20E':
        '''Linear approx Aua+uw'''
        pred_a=norm
        pred_a= ((pred_a.detach()).to('cpu').numpy())
        ui_pred= pred_a*trainpd['windnorm']+(trainpd['res_uw']**2+trainpd['res_vw']**2)**.5
        cos= cos.detach().to('cpu').numpy()
        sin= sin.detach().to('cpu').numpy()
        angle=np.rad2deg(np.arctan2(sin,cos))
        norm=np.log1p(ui_pred)
        norm_dim=ui_pred
        cos_or_cda=cos
        sin_or_cdw=sin
        print('we in', weight_path)

    elif name.split('_')[1]=='thin' and name.split('_')[3]=='small':
        '''Thin Ice Small Currents'''
        print('we in', weight_path)
        cda=norm
        cdw=cos
        pred_angle=sin

        pred_angle = pred_angle.to('cpu').detach().numpy()
        cda=cda.to('cpu').detach().numpy()
        cdw=cdw.to('cpu').detach().numpy()
        RHO_A,RHO_W=1.2,1000
        # # pred norm
        Na= np.sqrt((RHO_A*cda)/(RHO_W*cdw))
        ui_pred =Na*trainpd['windnorm']+(trainpd['res_uw']**2+trainpd['res_vw']**2)**.5
        norm,norm_dim, cos_or_cda, sin_or_cdw, angle, = np.log1p(ui_pred),ui_pred,cda,cdw,pred_angle
    else:
        norm= ((norm.detach()).to('cpu').numpy())
        norm_dim=np.expm1(norm)
        cos= cos.detach().to('cpu').numpy()
        sin= sin.detach().to('cpu').numpy()

        angle=np.rad2deg(np.arctan2(sin,cos))
        cos_or_cda=cos
        sin_or_cdw=sin
    return norm,norm_dim, cos_or_cda, sin_or_cdw, angle, name