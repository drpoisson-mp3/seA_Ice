import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle

from tqdm.auto import tqdm
from time import strftime

from AIce.functions import torchRMSE,trainloader,redim,getRMSE,testloader
from  AIce.models import NNforNormsandDirectAngles


# TRAINING A MODEL
# LOADING THE DATA FOR THE TRAINING

filename='../data/TrainsetD2C.csv'
bs=256
inputlist=['u_ERA5','v_ERA5','h_piomas','ssh_uw','ssh_vw']#,'bath', 'd2cwind']
buoy_in_meter_second=False
target='norm_and_angle'
log1p_zscore=False
model=NNforNormsandDirectAngles


datapd,dataset,dataloader,means,stds,maxes,labels=trainloader(filename, bs, inputlist, target, 
                log1p=True, log1p_zscore=log1p_zscore,
                static_threshold=1e-3, 
                log1pwind=False, shuffle=True, dotcross=False, no_static=True,
                model_norm_angle=True,direct_angles=True,
                buoy_in_meter_second=buoy_in_meter_second
                )
print(means,stds)

# Seperating the means and stds for the loop
if log1p_zscore==True:
    #Means
    MEAN_NORM=means['buoynorm']
    # STDS
    STD_NORM=stds['buoynorm']
mean_ua=means['u_ERA5']
mean_va=means['v_ERA5']

mean_uw=means['ssh_uw']
mean_vw=means['ssh_vw']

std_ua=stds['u_ERA5']
std_va=stds['v_ERA5']

std_uw=stds['ssh_uw']
std_vw=stds['ssh_vw']

# Training loop

device = torch.device(torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu')

# Hyperparameters
lr=10e-4
n_epoch=20
lam1=.50
lam2=.25
lam3=.25

print('Total Epoch: ', n_epoch)
print('Learning Rate: ', lr)
print(labels)


# saving name
print('DID YOU CHECK FOR THE RIGHT INPUT_TYPE')
input_type='SSH'
print(input_type, "<- is that what we want?")

saving_name=f'Aua+uw_{input_type}_{n_epoch}E_{lr}lr_{strftime("%d-%Hh_%Mm_%Ss")}'
month='4.1 SIMWG'
print(saving_name)
mlp256=model(len(labels[1])).to(device) # Model
optimizer = optim.Adam(mlp256.parameters(),lr=lr) # optimizers


# Setting up losses for plotting 
losses={
    'total':{},
    'A':{},
    'cos':{},
    'sin':{}
    } 
epoch_loss={
    'total':[],
    'A':[],
    'cos':[],
    'sin':[],
    } 
avg_losses={
    'total':{},
    'A':{},
    'cos':{},
    'sin':{}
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
        'A':[],
        'cos':[],
        'sin':[],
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

        target_norm=truth[:,0] # Tensor shape (N,) 

        target_angle=truth[:,1]
        target_cos=torch.cos(target_angle)
        target_sin=torch.sin(target_angle)

        # input velocities
        ua=inputs[:,0]*std_ua+mean_ua
        va=inputs[:,1]*std_va+mean_va
        norm_a=(ua**2+va**2)**.5

        uw=inputs[:,3]*std_uw+mean_uw
        vw=inputs[:,4]*std_vw+mean_vw
        norm_w=(uw**2+vw**2)**.5

        # zero the gradients,
        optimizer.zero_grad()
        # print(inputs[0])
        # Forward,
        pred_A,pred_angle=mlp256(inputs) # Tensor shape (N,), Tensor shape (N,), Tensor shape (N,) 

        norm_ui_pred=pred_A*norm_a+norm_w # pred in real space
        pred_norm = torch.log1p(norm_ui_pred)
        # pred_norm = (pred_norm - MEAN_NORM) / STD_NORM

        # pred sin/cos
        pred_cos = torch.cos(pred_angle)
        pred_sin = torch.sin(pred_angle)


        normloss = torchRMSE(target=target_norm, outputs=pred_norm)
        cosloss = torchRMSE(target=target_cos, outputs=pred_cos)
        sinloss = torchRMSE(target=target_sin, outputs=pred_sin)
        r = torch.sqrt(pred_cos**2 + pred_sin**2 + 1e-12)
        unitloss = ((r - 1) ** 2).mean()
        loss= lam1*normloss+lam2*(cosloss+sinloss)+lam3*unitloss

        # Backward
        loss.backward()

        # Optimize
        optimizer.step()

        # Saving Losses
        epoch_loss['total'].append(loss.item())
        epoch_loss['A'].append(normloss.item())
        epoch_loss['cos'].append(cosloss.item())
        epoch_loss['sin'].append(sinloss.item())
        # if epoch == 0 and i == 0:
        #     print('Target norm statistics:')
        #     print(target_norm.min().item(),
        #         target_norm.mean().item(),
        #         target_norm.max().item())
        
        # NEW: running average of each loss over the batches seen so far this epoch
        batch_bar.set_postfix({k: f'{np.mean(v):.4f}' for k, v in epoch_loss.items()})
    batch_bar.close()


    losses['total'][epoch]=epoch_loss['total']
    losses['A'][epoch]=epoch_loss['A']
    losses['cos'][epoch]=epoch_loss['cos']
    losses['sin'][epoch]=epoch_loss['sin']

    avg_losses['total'][epoch]=np.average(epoch_loss['total'])
    avg_losses['A'][epoch]=np.average(epoch_loss['A'])
    avg_losses['cos'][epoch]=np.average(epoch_loss['cos'])
    avg_losses['sin'][epoch]=np.average(epoch_loss['sin'])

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
ax.plot(x_avg, avg_losses['A'].values(),'ro' ,label='|A| Epoch-Average Loss')
ax.plot(x_avg, avg_losses['cos'].values(),'bo' ,label='Cos Epoch-Average Loss')
ax.plot(x_avg, avg_losses['sin'].values(),'go' ,label='Sin Epoch-Average Loss')

x_per_epoch=np.arange(0,per_epoch_len)
for i in range(n_epoch):
    xepoch=x_per_epoch+(i*per_epoch_len)
    ax.plot(xepoch,losses['total'][i],'k-', alpha=.3)
    ax.plot(xepoch,losses['A'][i],'r-', alpha=.3)
    ax.plot(xepoch,losses['cos'][i],'b-', alpha=.3)
    ax.plot(xepoch,losses['sin'][i],'g-', alpha=.3)

# ax.vlines(x_line,ymin=0,ymax = max_plot, linestyles= 'dashed', colors='cornflowerblue',alpha=.5, label='Epoch Starts')

ax.legend()

ax.set_ylim([0,max_plot])

ax.set_ylabel('Loss, non-dimensional')

ax.set_xlim([-50, n_epoch*per_epoch_len])
ax.set_xlabel('Epoch')

plt.savefig(f'..//{month}//outputs//loss_for_{saving_name}.png')
# plt.show()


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