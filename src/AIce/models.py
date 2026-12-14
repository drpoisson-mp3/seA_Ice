import torch
import torch.nn as nn
import torch.nn.functional as F


class firstNN(nn.Module):
    """First NN I made, predicts 2 outputs,
        i.e. it used to predict u/v.\n
        It is a MLP with Relu, n_inputs->128->64
        linear 64->2"""
    def __init__(self, n_inputs):
        """First NN I made, predicts 2 outputs,
        i.e. it used to predict u/v.\n
        It is a MLP with Relu, n_inputs->128->64
        linear 64->2"""
        super().__init__()
        self.fc1=nn.Linear(n_inputs,128)
        self.fc2=nn.Linear(128,64)
        # self.fc3=nn.Linear(64,32)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        # self.fc6=nn.Linear(8,4)
        self.final=nn.Linear(64,2)

    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        # x=F.sigmoid(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return x

class uv256NN(nn.Module):
    """To calculate u/v\n
        MLP: 256->128->64 with ReLu\n
        linear 64->2"""
    def __init__(self, n_inputs):
        """To calculate u/v\n
        MLP: 256->128->64 with ReLu\n
        linear 64->2"""
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        # self.fc6=nn.Linear(8,4)
        self.final=nn.Linear(64,2)

    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return x

class staticNN(nn.Module):
    """To calculate Staticity\n 
        MLP with Relu, n_inputs->256->128->64
        linear 64->1"""
    def __init__(self, n_inputs):
        """To calculate Staticity\n 
        MLP with Relu, n_inputs->256->128->64
        linear 64->1"""
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        # self.fc6=nn.Linear(8,4)
        self.final=nn.Linear(64,1)
        #self.fourier=nn.Linear(n_inputs,n_inputs)

    def forward(self,x):
        #x=torch.cos(self.fourier(x))
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return x

class NNforNorms(nn.Module):
    """THE FINAL LAYER IS NOT LINEAR FOR THE LOG1Ped Norms
        MLP with Relu, 256->128->64\n
        SOFTPLUS 64->2"""
    def __init__(self, n_inputs):
        """THE FINAL LAYER IS NOT LINEAR FOR THE LOG1Ped Norms
        MLP with Relu, 256->128->64\n
        SOFTPLUS 64->2"""
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        # self.fc6=nn.Linear(8,4)
        self.final=nn.Linear(64,1)
        #self.fourier=nn.Linear(n_inputs,n_inputs)

    def forward(self,x):
        #x=torch.cos(self.fourier(x))
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return F.softplus(x)


class NNforAngles(nn.Module):
    """MLP with Relu, 256->128->64->1\n
         finale layer linear noRelu64->1"""
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        # self.fc6=nn.Linear(8,4)
        self.final=nn.Linear(64,1)
        #self.fourier=nn.Linear(n_inputs,n_inputs)

    def forward(self,x):
        #x=torch.cos(self.fourier(x))
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return x



class linear(nn.Module):
    """"Simple single layer Linear model, """

    def __init__(self, n_inputs):
        super().__init__()
        self.linear=nn.Linear(n_inputs, 1)

    def forward(self,x):
        x=self.linear(x)
        return x


class simplrNNforNorms(nn.Module):
    """THE FINAL LAYER IS NOT LINEAR FOR THE LOG1Ped Norms
        MLP with Relu, 256->128->64\n
        SOFTPLUS 64->2"""
    def __init__(self, n_inputs):
        """THE FINAL LAYER IS NOT LINEAR FOR THE LOG1Ped Norms
        MLP with Relu, 256->128->64\n
        SOFTPLUS 64->2"""
        super().__init__()
        self.fc1=nn.Linear(n_inputs,16)
        self.fc2=nn.Linear(16,8)
        self.fc3=nn.Linear(8,4)
        # self.fc4=nn.Linear(32,16)
        # self.fc5=nn.Linear(16,8)
        self.fc6=nn.Linear(4,2)
        self.final=nn.Linear(2,1)
        #self.fourier=nn.Linear(n_inputs,n_inputs)

    def forward(self,x):
        #x=torch.cos(self.fourier(x))
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        x=F.relu(self.fc6(x))
        x=self.final(x)
        return F.softplus(x)

class simplrNNforAngles(nn.Module):
    """MLP with Relu, 256->128->64->1\n
         finale layer linear noRelu64->1"""
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,16)
        self.fc2=nn.Linear(16,8)
        self.fc3=nn.Linear(8,4)
        self.fc4=nn.Linear(4,2)
        self.final=nn.Linear(2,1)
        
        #self.fourier=nn.Linear(n_inputs,n_inputs)

    def forward(self,x):
        #x=torch.cos(self.fourier(x))
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        x=F.relu(self.fc4(x))

        # x=F.sigmoid(self.fc4(x))
        # x=F.sigmoid(self.fc5(x))
        # x=F.sigmoid(self.fc6(x))
        x=self.final(x)
        return x


class NNforNormsandAngles(nn.Module):
    """ MLP with Relu, 256->128->64\n
    Input: n_features (torch.tensor)\n
    Outputs: F.softplus(norm),cos, sin #(all tensors)\n
    The final layer is linear for the angles BUT NOT FOR the Norms (softplus= ln(1+e^x))\n
    Note that in normalizing the data, the norms are normalized by Log1P (so the output norms need to be Exp1m to be interpreted at inference)\n
    the cos/sin are already between -1 and 1.\n
         """
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        self.final=nn.Linear(64,3)


    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))

        x=self.final(x) # (batch, 3)
        norm = x[:,0]   # (batch,)
        cos = x[:,1]    # (batch,)
        sin = x[:,2]    # (batch,)
        return F.softplus(norm),cos, sin


class SUPERNNforNormsandAngles(nn.Module):
    """ MLP with Relu, 256->128->64\n
    Input: n_features (torch.tensor)\n
    Outputs: F.softplus(norm),cos, sin #(all tensors)\n
    The final layer is linear for the angles BUT NOT FOR the Norms (softplus= ln(1+e^x))\n
    Note that in normalizing the data, the norms are normalized by Log1P (so the output norms need to be Exp1m to be interpreted at inference)\n
    the cos/sin are already between -1 and 1.\n
         """
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,1028)
        self.fc2=nn.Linear(1028,512)
        self.fc3=nn.Linear(512,256)
        self.fc4=nn.Linear(256,128)
        self.fc5=nn.Linear(128,64)
        self.final=nn.Linear(64,3)


    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))
        x=F.relu(self.fc4(x))
        x=F.relu(self.fc5(x))
        x=self.final(x) # (batch, 3)
        norm = x[:,0]   # (batch,)
        cos = x[:,1]    # (batch,)
        sin = x[:,2]    # (batch,)
        return F.softplus(norm),cos, sin

class NNforNormsandDirectAngles(nn.Module):
    """ MLP with Relu, 256->128->64\n
    Input: n_features (torch.tensor)\n
    Outputs: F.softplus(norm),cos, sin #(all tensors)\n
    The final layer is linear for the angles BUT NOT FOR the Norms (softplus= ln(1+e^x))\n
    Note that in normalizing the data, the norms are normalized by Log1P (so the output norms need to be Exp1m to be interpreted at inference)\n
    \n
         """
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        self.final=nn.Linear(64,2)


    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))

        x=self.final(x) # (batch, 3)
        norm = x[:,0]   # (batch,)
        angle = x[:,1]    # (batch,)
        return F.softplus(norm),2*torch.pi*F.sigmoid(angle)-torch.pi

class thin_ice_currents_small(nn.Module):
    """ MLP with Relu, 256->128->64\n
    Input: n_features (torch.tensor)\n
    Outputs: F.softplus(norm),cos, sin #(all tensors)\n
    The final layer is 2pisigmoid(angle)-pi for the angles BUT NOT FOR the Norms (softplus= ln(1+e^x))\n
    Note that in normalizing the data, the norms are normalized by Log1P (so the output norms need to be Exp1m to be interpreted at inference)\n
    \n
         """
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1=nn.Linear(n_inputs,256)
        self.fc2=nn.Linear(256,128)
        self.fc3=nn.Linear(128,64)
        self.final=nn.Linear(64,3)


    def forward(self,x):
        x=F.relu(self.fc1(x))
        x=F.relu(self.fc2(x))
        x=F.relu(self.fc3(x))

        x=self.final(x) # (batch, 3)
        cda = x[:,0]  
        cdw = x[:,1] # (batch,)
        angle = x[:,2]    # (batch,)
        return F.softplus(cda),F.softplus(cdw), 2*torch.pi*F.sigmoid(angle)-torch.pi 

