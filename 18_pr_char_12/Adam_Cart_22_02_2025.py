'''
Від зміни щвидкості навчання та параметра бета2'''

import numpy as np
import array as arr
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# оголошення за задання необхідних змінних
hiddenSize=28 # кількість нейронів на прихованому шарі
alpha = 0.4 # швидкість навчання (коефіцієнт альфа)
eps = 0.00000001 # бажана точнсть навчання
num =12# кількість шарів
beta1=0.9
beta2=0.9999
arr_eps = [] # масив для значень похибки навчання
arr_age = [] # масив для значень кількості епох навчання

# задання тренувального набору даних




def sigmoid(x): # функція активації
    c=1
    return 1 / (1 + np.exp(-x*c))
    #return 1+0.5*np.arctan(x)
    
    #return c*x
    #return (np.exp(c*x)-np.exp(-c*x)) / (np.exp(c*x) + np.exp(-c*x))
def sigmoid_output_to_derivative(output): # метод обчислення похідної від функції активації
    c=1
    #return c
    return output*c*(1 - output)
    #return 1 - output**2
def gen_synapse(x, y, hiddenSize, num): # генерація початкових ваг
    synapse = []
    np.random.seed(1)

    for i in range(num):
        if i == 0:
            synapse.append(2 * np.random.random((len(x[0]),hiddenSize)) - 1)
        elif i == num - 1:
            synapse.append(2 * np.random.random((hiddenSize,len(y[0]))) - 1)
        else:
            synapse.append(2 * np.random.random((hiddenSize,hiddenSize)) - 1)
    return synapse
    


Numt1=[0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
Numt2=[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]
Numt3=[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]

Num81=[1,1,1,1,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,1,1,1,1]
Num82=[1,1,0,1,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,1,1,1,1]
Num83=[1,1,1,1,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,1,1,1,0]
Num84=[1,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,1,1,1,1]
Num85=[1,1,1,1,1,0,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,1]

Num91=[1,1,1,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,0]
Num92=[1,0,1,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,0]
Num93=[1,1,1,0,1,0,0,1,1,0,0,1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,0]
Num94=[1,1,1,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,1,0,0,0,0,0,1,0,0,0]
Num95=[1,1,1,1,0,0,0,1,1,0,0,1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,0]

Num01=[1,1,1,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1]
Num02=[1,1,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1]
Num03=[1,1,1,1,1,0,0,1,0,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1]
Num04=[1,1,1,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,0,0,0,1,1,1,1,1]
Num05=[1,1,1,1,1,0,0,1,1,0,1,1,1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1]

Num21=[1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,1,1,1]
Num22=[1,1,1,1,0,0,0,1,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,1,1,1]
Num23=[1,1,1,1,1,0,0,0,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,1,1,1]
Num24=[1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,1,1,0]
Num25=[1,1,1,1,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,0,1,0,0,0,0,1,1,1]

Num31=[1,1,1,1,0,0,0,1,0,0,0,1,0,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num32=[1,1,1,0,0,0,0,1,0,0,0,1,0,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num33=[1,1,1,1,0,0,0,0,0,0,0,1,0,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num34=[1,1,1,1,0,0,0,1,0,0,0,1,0,1,1,1,0,0,0,1,0,0,0,0,1,1,1,1]
Num35=[1,1,1,1,0,0,0,1,0,0,0,1,0,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0]

Num41=[1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num42=[0,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num43=[1,0,0,0,1,0,0,1,1,0,0,1,1,1,1,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num44=[1,0,0,1,1,0,0,1,1,0,0,1,1,1,1,1,0,0,0,1,0,0,0,1,0,0,0,0]
Num45=[1,0,0,1,1,0,0,1,1,0,0,1,1,0,1,1,0,0,0,1,0,0,0,1,0,0,0,1]

Num61=[0,0,0,1,0,0,1,0,0,1,0,0,1,1,1,1,1,0,0,1,1,0,0,1,1,1,1,1]
Num62=[0,0,0,1,0,0,1,0,0,0,0,0,1,1,1,1,1,0,0,1,1,0,0,1,1,1,1,1]
Num63=[0,0,0,1,0,0,1,0,0,1,0,0,1,1,1,1,1,0,0,1,1,0,0,1,1,1,1,0]
Num64=[0,0,0,1,0,0,1,0,0,1,0,0,1,1,1,1,1,0,0,1,0,0,0,1,1,1,1,1]
Num65=[0,0,0,1,0,0,1,0,0,1,0,0,1,1,1,1,1,0,0,1,1,0,0,0,1,1,1,1]

Num71=[1,1,1,1,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0]
Num72=[0,1,1,1,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0]
Num73=[1,1,0,1,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0]
Num74=[1,1,1,1,1,0,0,1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0]
Num75=[1,1,1,1,1,0,0,1,0,0,1,0,0,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0]


Num11=[0,0,0,1,0,0,1,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num12=[0,0,0,0,0,0,1,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num13=[0,0,0,1,0,0,1,1,0,1,0,0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1]
Num14=[0,0,0,1,0,0,1,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,0]
Num15=[0,0,0,1,0,0,1,1,0,1,0,1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0,1]

Num51=[1,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num52=[1,1,1,0,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num53=[0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num54=[1,1,1,1,1,0,0,0,0,0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
Num55=[1,1,1,1,1,0,0,0,1,0,0,0,1,0,1,1,0,0,0,1,0,0,0,1,1,1,1,1]
#Num56=[1,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,0,0,0,0,1,1,1,1,1]
#Num57=[1,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0,0,0,1,0,0,0,1,1,1,1,0]
             
NumEpt= [ Numt1, Numt2, Numt3]
Num0X=[Num01,Num02, Num03,Num04,Num05]
Num2X=[Num21,Num22, Num23,Num24,Num25]
Num3X=[Num31,Num32, Num33,Num34,Num35]
Num4X=[Num41,Num42, Num43,Num44,Num45]
Num6X=[Num61,Num62, Num63,Num64,Num65]
Num7X=[Num71,Num72, Num73,Num74,Num75]
Num8X=[Num81,Num82, Num83,Num84,Num85]
Num9X=[Num91,Num92, Num93,Num94,Num95]          
Num1X=[Num11,Num12, Num13,Num14,Num15]
Num5X=[Num51,Num52,Num53, Num54, Num55]
XX=[Num0X,Num1X,Num2X,Num3X,Num4X,Num5X,Num6X,Num7X,Num8X,Num9X]

NumEpY=[[0],[0],[0]]
Num0Y=[[1],[1],[1],[1],[1]]
Num1Y=[[1],[1],[1],[1],[1]]
Num2Y=[[1],[1],[1],[1],[1]]
Num3Y=[[1],[1],[1],[1],[1]]
Num4Y=[[1],[1],[1],[1],[1]]
Num5Y=[[1],[1],[1],[1],[1]]
Num6Y=[[1],[1],[1],[1],[1]]
Num7Y=[[1],[1],[1],[1],[1]]
Num8Y=[[1],[1],[1],[1],[1]]
Num9Y=[[1],[1],[1],[1],[1]]
YY=[Num0Y,Num1Y,Num2Y,Num3Y,Num4Y,Num5Y,Num6Y,Num7Y,Num8Y,Num9Y]
X00=[];X0=X00+NumEpt
for znaX0 in XX[0]: X0.append(znaX0)

X11=[];X1=X11+NumEpt
for znaX1 in XX[1]: X1.append(znaX1)

X22=[];X2=X22+NumEpt
for znaX2 in XX[2]: X2.append(znaX2)

X33=[];X3=X33+NumEpt
for znaX3 in XX[3]: X3.append(znaX3)

X44=[];X4=X44+NumEpt
for znaX4 in XX[4]: X4.append(znaX4)

X55=[];X5=X55+NumEpt
for znaX5 in XX[5]: X5.append(znaX5)

X66=[];X6=X66+NumEpt
for znaX6 in XX[6]: X6.append(znaX6)

X77=[];X7=X77+NumEpt
for znaX7 in XX[7]: X7.append(znaX7)

X88=[];X8=X88+NumEpt
for znaX8 in XX[8]: X8.append(znaX8)

X99=[];X9=X99+NumEpt
for znaX9 in XX[9]: X9.append(znaX9)

xx=np.array([X0,X1,X2,X3,X4,X5,X6,X7,X8,X9])
#print('testov_masuv_X=',xx, len(xx[0]),len(xx),type(xx))

Y00=[];Y0=Y00+NumEpY
for znaY0 in YY[0]: Y0.append(znaY0)

Y11=[];Y1=Y11+NumEpY
for znaY1 in YY[1]: Y1.append(znaY1)

Y22=[];Y2=Y22+NumEpY
for znaY2 in YY[2]: Y2.append(znaY2)

Y33=[];Y3=Y33+NumEpY
for znaY3 in YY[3]: Y3.append(znaY3)

Y44=[];Y4=Y44+NumEpY
for znaY4 in YY[4]: Y4.append(znaY4)

#print(Y1)
Y55=[];Y5=Y55+NumEpY
for znaY5 in YY[5]: Y5.append(znaY5)

Y66=[];Y6=Y66+NumEpY
for znaY6 in YY[6]: Y6.append(znaY6)

Y77=[];Y7=Y77+NumEpY
for znaY7 in YY[7]: Y7.append(znaY7)

Y88=[];Y8=Y88+NumEpY
for znaY8 in YY[8]: Y8.append(znaY8)

Y99=[];Y9=Y99+NumEpY
for znaY9 in YY[9]: Y9.append(znaY9)
#print(Y5)
yy=np.array([Y0,Y1,Y2,Y3,Y4,Y5,Y6,Y7,Y8,Y9])
#print('testov_masuv_Y=', yy,type(yy))
YYY=np.array([Num0Y,Num1Y,Num2Y,Num3Y,Num4Y,Num5Y,Num6Y,Num7Y,Num8Y,Num9Y])
XXX=np.array([Num0X,Num1X,Num2X,Num3X,Num4X,Num5X,Num6X,Num7X,Num8X,Num9X])
nn=len(X0)
mm=len(xx)
kilkist=arr.array('d',[])
chastota=arr.array('d',[])   
delta_n=arr.array('d',[])              
delta=arr.array('d',[])
delta_pox=arr.array('d',[])
XX=arr.array('d',[])
xxx=arr.array('d',[])
arr_age=arr.array('d',[])
arr_eps=arr.array('d',[])
alpha_x=arr.array('d',[])
epsilon=arr.array('d',[])
layer_errors=arr.array('d',[])
kilkist_alpha=arr.array('d',[])
ages=10
crok=0.001
ee=0.01
print('цифр=',mm, 'krok=',crok,'iter=',ages,YYY.shape, XXX.shape )
px=arr.array('d',[])
py=arr.array('d',[])
pc=[]

def Cart(x,y,beta2,beta1,alpha):
    
    D=[]
    X=arr.array('d',[])
    Y=arr.array('d',[])
    deltas=arr.array('d',[])    
    m=[]
    v=[]
    d=arr.array('d',[])
    vhat=[]
    chvud=arr.array('d',[])
    chvud1=arr.array('d',[])   
    def training(x, y, alpha, eps, hiddenSize, synapse, num, arr_age, arr_eps, alpha_x, chastota, xx, delta_n, xxx, epsilon, kilkist,kilkist_alpha, beta1, beta2): # метод навчання нейронної мережі
               
        delta=[]
        #print("Навчання нейронної мережі")
        age = 1
           
        while True:
            age += 1
            layers = []
            layer_errors = []
            layer_deltas = []
            for i in range (num + 1):
                if i == 0:
                    layers.append(x)
                else:
                    layers.append(sigmoid(np.dot(layers[i - 1],synapse[i - 1])))
                    ##print((np.dot(layers[i - 1],synapse[i - 1])).shape,'synapse[i - 1].shape','i - 1',i - 1,synapse[i - 1].shape)
                ##print('i',i,'np.array(layers).shape',np.array(layers[i]).shape)
            d=[]    
              
            layer_errors.append(layers[num] - y)

            e = np.mean(np.abs(layer_errors[0]))
            ##print('layers[num]',layers[num].shape,'layer_errors',layer_errors,len(layer_errors),'layer_errors.shape',np.array(layer_errors).shape)
            if (age % 1) == 0:
                arr_age.append(age)
                arr_eps.append(e)
                alpha_x.append(alpha)
                #print("Похибка на " + str(age) + " ітерації: " + str(e))'''

            if(age >ages):
                break

            if (e < eps):
                #print("Точність " + str(round(e, 4)) + " досягнута за " + str(age) + " епох(и)")
                break

            layer_deltas.append(layer_errors[0] * sigmoid_output_to_derivative(layers[num]))
            m=np.zeros(5)
            v=np.zeros(5)
            m=np.append(m, beta1/(age+1) * 0 + np.array(1.0 - beta1/(age+1)) * layer_deltas)
            v=np.append(v,(beta2 * 0 + (1.0 - beta2) * layer_deltas[0]**2))
            vhat=np.array(v)
            
            #d=m[1]/np.sqrt(v[1]+ 1e-8)
            #print('layer_deltas',np.array(layer_deltas).shape,layer_deltas)
            #d.shape=(5,1)
            
            #print(d)
            #d=[d]* int(hiddenSize)
            #d0.shape(5,8)
            #print('d',d)
            #layer_deltas=[np.array(layer_deltas)]*int(hiddenSize)
            #print('layer_deltas', np.array(layer_deltas).shape)
            #layer_deltas.shape=(hiddenSize,5)
            for j in range (num):
                #print('j',j,'num - 1 - j',num - 1 - j,'layer_deltas',len(layer_deltass[j]),np.array(layer_deltass[j]).shape,len(synapse[num - 1 - j]),np.array(synapse[num - 1 - j]).shape)
                #print('layer_deltas', layer_deltas,'synapse[num - 1 - j]', synapse[num - 1 - j])
                layer_errors.append(((np.array(layer_deltas[j])).dot(synapse[num - 1 - j].T)))
                #print('layer_deltas[j]',len(layer_deltas),len(synapse[num - 1 - j]),'layer_deltas',layer_deltas)
                layer_errorss=((np.array(layer_deltas[j]))).dot(synapse[num - 1 - j].T)
                layer_deltas.append(layer_errorss * sigmoid_output_to_derivative(layers[num - 1 - j]))
                layer_deltass=layer_errorss * sigmoid_output_to_derivative(layers[num - 1 - j])
                ##print('j',j,'num - 1 - j',num - 1 - j,'layer_deltass',len(layer_deltass[j]),np.array(layer_deltass[j]).shape,'synapse',len(synapse[num - 1 - j]),np.array(synapse[num - 1 - j]).shape,'layers[num - 1 - j]',layers[num - 1 - j].shape)
                #d[i+1]=layer_deltas[i]*((d[i]*1.0001)-(((d[i]*(layer_deltas[i+1]-layer_deltas[i])))*((d[i]*(layer_deltas[i+1]-layer_deltas[i]))))/(((layer_deltas[i+1]-layer_deltas[i]))*(d[i]*(layer_deltas[i+1]-layer_deltas[i]))))
                # m(t) = beta1(t) * m(t-1) + (1 - beta1(t)) * g(t)
                #print('num=', num,'i=',i,'i-1=', i-1, 'i+1=',i+1, len(m[i-1]), len (layer_deltas[i]))                
                #for jj in range(len(m)):
                m=np.append(m,beta1 * m[len(m)-1] + (1.0 - beta1) * layer_deltass)
                ms = beta1 * m[len(m)-1] + (1.0 - beta1) * layer_deltass
                m1=ms/(1-beta1**(age+1))
                #print('m',m[j],'j',j,len(m))                
                # v(t) = beta2 * v(t-1) + (1 - beta2) * g(t)^2
                #for jj in range(len(m)):
                v=np.append(v,(beta2 * v[len(v)-1]) + (1.0 - beta2) * layer_deltass**2)
                vs = (beta2 * v[len(v)-1]) + (1.0 - beta2) * layer_deltass**2
                v1=vs/(1-beta2**(age+1))
                #v.append([v[j]])
                #print('i=',i)
                # vhat(t) = max(vhat(t-1), v(t))
                #vhat = max( max(vhat.reshape(-1,1)), max(v.reshape(-1,1)))
                #print('np.sqrt(v1+ 1e-8)',(v1+ 1e-8)**0.5)
                dd= m1/((v1+ 1e-8)**0.5)
                # x(t) = x(t-1) - alpha(t) * m(t) / sqrt(vhat(t)))
                #d[i+1] = (beta1**(age+1) * m[i-1] + (1.0 - beta1**(age+1)) * layer_deltas[i]) / (np.sqrt((max(np.array((beta2 * v[i-1]) + (1.0 - beta2) * layer_deltas[i]**2).reshape(-1,1))) + 1e-8)) 
                ##print('dd',len(dd),'dd',np.array(dd).shape)
                #dd.shape=(5,20)
                d.append(dd)                                                                     
                ##print('layer_deltass',layer_deltass.shape)
                #d.shape=(5,5,20)
                
            #print('d',d)
            #print('d',np.array(d).shape,'dd',np.array(dd).shape)
                
                
            for ii in range (num):
                #print(layers[ii],synapse[ii])
                ##print('ii+1',ii+1,'num-1-ii',num-1-ii,'layers',layers[ii+1].shape,'d',np.array(d[num-1-ii]).shape,'synapse[num - 1 - ii]',synapse[ii].shape)
                synapse[ii] -= alpha * (np.dot(d[num-1-ii].T,layers[ii+1]))
                #print('np.mean(synapse[num - 1 - i])'+str(synapse[num - 1 - i])+'='+str(np.mean(synapse[num - 1 ])))
                #print(alpha.shape, (layers[num - 1 - ii].T).shape,d[ii].shape)
                delta.append(np.mean(synapse[num - 1]))
            #print(alpha *(np.dot(d[0].T,layers[3])))
            for jj in range (hiddenSize):
                
                X.append(alpha *(np.dot(d[num-1-ii].T,layers[ii+1]))[jj])
                #Y.append(layer_errors[2][0][jj])
                
                #Y.append(alpha *(np.dot(d[num-1-ii].T,layers[ii+1]))[jj])
                #print('v[0][0]=',v[0][0],'m[0][0]=',m[0][0])
                #chvud.append(v[0][0])
                #chvud1.append(m[0][0])
                deltas.append(e)
            #print('X',X)
            #print(layer_errors)
    synapse = gen_synapse(x, y, hiddenSize, num)        
    training(x, y, alpha, eps, hiddenSize, synapse, num, arr_age, arr_eps, alpha_x, chastota, XX, delta_n, xxx, epsilon, kilkist,kilkist_alpha, beta1, beta2)
    #D=np.array(D)    
    X=np.array(X)
    Y=np.array(Y)
    chvud=np.array(chvud)
    chvud1=np.array(chvud1)
    deltas=np.array(deltas)
    #layer_errors=np.array(layer_errors)
    nn=len(X) 
    #print(len(X),min(X),max(X))
    #print('Y', len(delta), min(delta),max(delta))
    
    #X.shape=(ages-1),28
    #Y.shape=(ages-1),28
    #X.reshape(10,8*28)
    #print('X',len(X),min(X),max(X))
    #Y.reshape(10,8*28)
    for ii in range((hiddenSize)-1):           
        if(abs(X[ii+1])>150):
            c='black'
            return(c) 
            break
        #D.append((X[ii+1])**2+(Y[ii+1])**2)
        D.append((X[ii+1])**2+(X[ii])**2)
         #print('D',len(D), min(D),max(D))
    c='white'
    try:
        if(abs(D[14]-D[13])<ee): c='red'; return(c)
        if(abs(D[14]-D[12])<ee): c='orange'; return(c)
        if(abs(D[14]-D[11])<ee): c='yellow'; return(c)
        if(abs(D[14]-D[10])<ee): c='green'; return(c)
        if(abs(D[14]-D[9])<ee): c='cyan'; return(c)
        if(abs(D[14]-D[8])<ee): c='blue'; return(c)
        if(abs(D[14]-D[7])<ee): c='violet'; return(c)
        if(abs(D[14]-D[6])<ee): c='#000080'; return(c)
        if(abs(D[14]-D[5])<ee): c='#9370DB'; return(c)
        if(abs(D[14]-D[4])<ee): c='#9932CC'; return(c)
        if(abs(D[14]-D[3])<ee): c='#DDA0DD'; return(c)
        if(abs(D[14]-D[2])<ee): c='#C71585'; return(c)
        if(abs(D[14]-D[1])<ee): c='#191970'; return(c)
        if(abs(D[14]-D[0])<ee): c='#DB7093'; return(c)
        
    except IndexError:
        return(c)
    else: return(c)
for j in range(len(YYY)):
    x=np.array(XXX[j])
    y=np.array(YYY[j])

    
    for beta1 in np.arange(0.0,0.9999,crok):
        print('beta1',round(beta1,6), 'цифра=',j)
        for beta2 in np.arange(0.0,0.999,crok):
            #print('c0',c0)
            c=Cart(x,y,beta2,beta1,alpha)
            px.append(beta1)
            py.append(beta2)
            pc.append(c)
            #print(pc)
    #print(len(pc),len(px),len(py))
    plt.scatter(py,px,marker=',',s=0.2,color=pc)
    plt.title('dynamic mode maps')
    plt.xlabel('$beta2$',fontsize=14)
    plt.ylabel('$beta1$',fontsize=14)
    fig = plt.gcf()
    plt.savefig("2025"+'Цифра='+str(j) +'Вибір_4х7_Adam_Car_Mas_5'+'num='+str(num)+ 'Neirn='+str(hiddenSize)+'B1_0.9_B2_0.99_0.99999'+'alpha='+str(alpha)+'e='+str(ee)+'crok='+str(crok)+'iter='+str(ages)+'iter_.png' ,dpi=300)
    plt.clf()
    #plt.show()
    