import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle
import os

from tqdm.auto import tqdm
from time import strftime


from AIce.functions import torchRMSE,trainloader,redim,getRMSE,testloader,get_output,OneD_analysis_cda_cdw
from  AIce.models import thin_ice_currents_small

# TRAINING A MODEL
# LOADING THE DATA FOR THE TRAINING
filename='../data/TrainsetD2C.csv'
bs=256
inputlist=['u_ERA5','v_ERA5','h_piomas','ssh_uw','ssh_vw', 'd2cwind']
buoy_in_meter_second=True
log1p_zscore=False
target='u/v_and_angle'
model=thin_ice_currents_small
print('Loading ', filename, 'batchsize ', bs , 'target ', target, 'buoy in m/s?', buoy_in_meter_second )


datapd,dataset,dataloader,means,stds,maxes,labels=trainloader(filename, bs, inputlist, target, 
                log1p=False, log1p_zscore=False,
                static_threshold=1e-3, 
                log1pwind=False, shuffle=True, dotcross=False, no_static=True,
                model_norm_angle=True,direct_angles=True,
                buoy_in_meter_second=buoy_in_meter_second
                )
print(means,stds)

# Seperating the means and stds for the loop
#Means
MEAN_UI=means['u_buoy']
MEAN_VI=means['v_buoy']

MEAN_UA=means['u_ERA5']
MEAN_VA=means['v_ERA5']

MEAN_UW=means['ssh_uw']
MEAN_VW=means['ssh_vw']
# STDS
STD_UI=stds['u_buoy']
STD_VI=stds['v_buoy']

STD_UA=stds['u_ERA5']
STD_VA=stds['v_ERA5']

STD_UW=stds['ssh_uw']
STD_VW=stds['ssh_vw']

#Defining other constants
RHO_A=1.2 #kg/m^3
log_rhoa=np.log(RHO_A)

RHO_W=1000 # kg/m^3
log_rhow=np.log(RHO_W)
# SQRT_RHO=np.sqrt(RHO_A/RHO_W)
# Training loop

device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')

# Hyperparameters
lr=10e-4
n_epoch=20
prior_weight=.01
cda_prior=1.2*1e-3
log_cda_prior=np.log(cda_prior)

cdw_prior=5*1e-3
log_cdw_prior=np.log(cdw_prior)

lam1=.5
lam2=.25
lam3=.25

print('Total Epoch: ', n_epoch)
print('Learning Rate: ', lr)
print(labels)


# # saving name
print('DID YOU CHECK FOR THE RIGHT INPUT_TYPE')
input_type='SSH-and-D2C'
print(input_type, "<- is that what we want?")

saving_name=f'tisc_{input_type}_{prior_weight}P_{n_epoch}E_{lr}lr_{strftime("%d-%Hh_%Mm_%Ss")}'
month='4.1 SIMWG'
print('Saving Name: ', saving_name)
mlp256=thin_ice_currents_small(len(labels[1])).to(device) # Model
optimizer = optim.Adam(mlp256.parameters(),lr=lr) # optimizers


# Setting up losses for plotting 
losses={
    'total':{},
    'norm':{},
    'cos':{},
    'sin':{},
    'cda_prior':{},
    'cdw_prior':{},
    } 
epoch_loss={
    'total':[],
    'norm':[],
    'cos':[],
    'sin':[],
    'cda_prior':{},
    'cdw_prior':{},
    } 
avg_losses={
    'total':{},
    'norm':{},
    'cos':{},
    'sin':{},
    'cda_prior':{},
    'cdw_prior':{},
    } 


# Setting up the overaching progress bar
epoch_bar = tqdm(range(n_epoch), 
                 desc='Training',            # NEW (outer bar)
                 position=0, 
                 unit='epoch')

for epoch in (epoch_bar):
    # Using the bar print out so no print('Starting Epoch ',epoch)
    
    # resetting loss trackers
    curpercent=0
    epoch_loss={
        'total':[],
        'norm':[],
        'cos':[],
        'sin':[],
        'cda_prior':[],
        'cdw_prior':[],
        } 
    batch_bar = tqdm(dataloader, 
                     desc=f'Epoch {epoch+1}/{n_epoch}',   # NEW (inner bar)
                     position=1, 
                     leave=False, 
                     unit='batch')
    
    for i,data in enumerate(batch_bar): # using bars

        # get the inputs and the target
        truth,inputs= data[0].to(device),data[1].to(device)
        # truth is tensor shape [256, 3]
        # inputs is tensor shape [256, n_inputs]

        # UI
        target_ui=truth[:,0]*STD_UI+MEAN_UI # Tensor shape (N,) 
        target_vi=truth[:,1]*STD_VI+MEAN_VI
        # Uw
        uw=inputs[:,3]*STD_UW+MEAN_UW
        vw=inputs[:,4]*STD_VW+MEAN_VW
        # |ui-uw|
        x_diff_square=torch.square(torch.sub(target_ui, uw)) # components wise
        y_diff_square=torch.square(torch.sub(target_vi, vw))
        norm_diff_ui_uw= torch.sqrt(torch.add(x_diff_square, y_diff_square)) # |ui-uw|

        # Ua 
        ua=inputs[:,0]*STD_UA+MEAN_UA
        va=inputs[:,1]*STD_VA+MEAN_VA
        norm_a=(ua**2+va**2)**.5

        # target angles
        target_angle=truth[:,2]  # Tensor shape (N,)
        target_cos = torch.cos(target_angle)
        target_sin = torch.sin(target_angle)

        # zero the gradients,
        optimizer.zero_grad()
        # print(inputs[0])

        # Forward,
        cda,cdw,pred_angle=mlp256(inputs) # Tensor shape (N,), Tensor shape (N,), Tensor shape (N,) 



        # pred sin/cos
        pred_cos = torch.cos(pred_angle)
        pred_sin = torch.sin(pred_angle)

        # pred norm

        logwind = .5*(log_rhoa+torch.log(cda))+torch.log(norm_a)

        logwater_ice=.5*(log_rhow+torch.log(cdw))+torch.log(norm_diff_ui_uw)
        


        normloss = torchRMSE(target=logwind, outputs= logwater_ice)
        cosloss = torchRMSE(target=target_cos, outputs=pred_cos)
        sinloss = torchRMSE(target=target_sin, outputs=pred_sin)
        cda_prior_loss= torchRMSE(torch.log(cda),log_cda_prior)
        cdw_prior_loss= torchRMSE(torch.log(cdw), log_cdw_prior)
        r = torch.sqrt(pred_cos**2 + pred_sin**2 + 1e-12)
        unitloss = ((r - 1) ** 2).mean()
        loss= lam1*normloss+lam2*(cosloss+sinloss) +lam3*unitloss + prior_weight*(cda_prior_loss+cdw_prior_loss)

        # Backward
        loss.backward()

        # Optimize
        optimizer.step()

        # Saving Losses
        epoch_loss['total'].append(loss.item())
        epoch_loss['norm'].append(normloss.item())
        epoch_loss['cos'].append(cosloss.item())
        epoch_loss['sin'].append(sinloss.item())
        epoch_loss['cda_prior'].append(cda_prior_loss.item())
        epoch_loss['cdw_prior'].append(cdw_prior_loss.item())        
        # NEW: running average of each loss over the batches seen so far this epoch
        batch_bar.set_postfix({k: f'{np.mean(v):.4f}' for k, v in epoch_loss.items()})
    batch_bar.close()


    losses['total'][epoch]=epoch_loss['total']
    losses['norm'][epoch]=epoch_loss['norm']
    losses['cos'][epoch]=epoch_loss['cos']
    losses['sin'][epoch]=epoch_loss['sin']
    losses['cda_prior'][epoch]=epoch_loss['cda_prior']
    losses['cdw_prior'][epoch]=epoch_loss['cdw_prior']

    avg_losses['total'][epoch]=np.average(epoch_loss['total'])
    avg_losses['norm'][epoch]=np.average(epoch_loss['norm'])
    avg_losses['cos'][epoch]=np.average(epoch_loss['cos'])
    avg_losses['sin'][epoch]=np.average(epoch_loss['sin'])
    avg_losses['cda_prior'][epoch]=np.average(epoch_loss['cda_prior'])
    avg_losses['cdw_prior'][epoch]=np.average(epoch_loss['cdw_prior'])
    # NEW: outer bar shows the average losses of the epoch that just finished
    epoch_bar.set_postfix({k: f'{v[epoch]:.4f}' for k, v in avg_losses.items()})
    # NEW (optional): permanent per-epoch record that doesn't break the bars
    epoch_bar.write(f'Epoch {epoch+1}: ' + ' | '.join(f'{k}={v[epoch]:.4f}' for k, v in avg_losses.items()))

# Making a loss plot
fig,ax = plt.subplots(

)

per_epoch_len=len(losses['total'][0])
max_plot=losses['total'][0][0]

x_line= np.arange(0,n_epoch)*per_epoch_len
x_avg=x_line+(per_epoch_len//2)
ax.plot(x_avg, avg_losses['total'].values(),'ko', label='Total Epoch-Average Loss ')
ax.plot(x_avg, avg_losses['norm'].values(),'ro' ,label='Norm Epoch-Average Loss')
ax.plot(x_avg, avg_losses['cos'].values(),'bo' ,label='Cos Epoch-Average Loss')
ax.plot(x_avg, avg_losses['sin'].values(),'go' ,label='Sin Epoch-Average Loss')
ax.plot(x_avg, avg_losses['cda_prior'].values(),'rx' ,label='cda_prior Epoch-Average Loss')
ax.plot(x_avg, avg_losses['cdw_prior'].values(),'bx' ,label='cdw_prior Epoch-Average Loss')
x_per_epoch=np.arange(0,per_epoch_len)
for i in range(n_epoch):
    xepoch=x_per_epoch+(i*per_epoch_len)
    ax.plot(xepoch,losses['total'][i],'k-', alpha=.3)
    ax.plot(xepoch,losses['norm'][i],'r-', alpha=.3)
    ax.plot(xepoch,losses['cos'][i],'b-', alpha=.3)
    ax.plot(xepoch,losses['sin'][i],'g-', alpha=.3)
    ax.plot(xepoch, losses['cda_prior'][i], 'r', linestyle='dotted', alpha=.3)
    ax.plot(xepoch, losses['cdw_prior'][i], 'r', linestyle='dotted', alpha=.3)
# ax.vlines(x_line,ymin=0,ymax = max_plot, linestyles= 'dashed', colors='cornflowerblue',alpha=.5, label='Epoch Starts')

ax.legend()

ax.set_ylim([0,max_plot])

ax.set_ylabel('Loss, non-dimensional')

ax.set_xlim([-50, n_epoch*per_epoch_len])
ax.set_xlabel('Batch')

plt.savefig(f'..//{month}//outputs//loss_for_{saving_name}.png')
plt.show()


# Saving the model and it's info
torch.save(mlp256.state_dict(), f'..//{month}//weights//{saving_name}.pt')

with open(f'..//{month}//weights//{saving_name}.txt','w') as f:
    f.write(f'Model: {mlp256._get_name()} (on gpu)\n')
    f.write(f'Trained on: {filename}\n')
    f.write(f'Weights: {saving_name}.pt\n')
    f.write(f'Associated inputs: {list(labels[1].values)}\n')
    f.write(f'Buoy in Meter/second ?: {buoy_in_meter_second}\n')
    if log1p_zscore==True:
        f.write(f'Log1ped-buoynorm [means, std]: [{MEAN_NORM},{STD_NORM}]\n')
# Store Losses (serialize)
with open(f'..//{month}//outputs//loss_{saving_name}.pickle', 'wb') as handle:
    pickle.dump(losses, handle, protocol=pickle.HIGHEST_PROTOCOL)