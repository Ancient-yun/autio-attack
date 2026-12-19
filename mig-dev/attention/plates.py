"""Numerical plots on the same frame of each original video. Full-size lossless PNG plates."""
from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize
import base64

for font in ['malgun.ttf','malgunbd.ttf']:
    font_manager.fontManager.addfont('C:/Windows/Fonts/'+font)
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
PALETTE={
 'peak':['#19225a','#4e369a','#a83a98','#e45067','#ff9944','#fff27a'],
 'js':['#142550','#235099','#007e98','#00afa1','#a0db71','#ffed59'],
 'delta':['#0954e2','#48aeff','#f9fcff','#ff815f','#c7133c'],
 'entropy':['#23215e','#4064be','#04b4b8','#b1e570','#fff376'],
 'branch':['#19225a','#4e369a','#a83a98','#e45067','#ff9944','#fff27a']}
LIMIT={'peak':(.065,.175),'js':(.006,.034),'delta':(-.018,.018),'entropy':(.88,.99),'branch':(0,.10)}
headers={'peak':['원음  C','MUTE  M','Flow Bridge  H'],
         'js':['원음 ↔ MUTE','원음 ↔ Flow Bridge','MUTE ↔ Flow Bridge'],
         'delta':['MUTE - 원음','Flow Bridge - 원음','Flow Bridge - MUTE']}
title={'peak':'입술 경로가 어떤 위치에서 음성 토큰을 강하게 선택했나',
       'js':'음성 토큰의 가중치 분포가 어디에서 달라졌나',
       'delta':'어디에서 음성 토큰에 대한 집중도가 높아지거나 낮아졌나'}
key={'peak':'토큰 최대 가중치   ·   밝을수록 한 토큰에 더 집중',
     'js':'Jensen–Shannon 발산   ·   밝을수록 분포 차이가 큼',
     'delta':'최대 가중치 변화   ·   파랑은 감소, 빨강은 증가'}
def triple(x,mode):
    if mode=='delta':return [x[b+'_peak']-x[a+'_peak'] for a,b in PAIRS]
    return [x[n+'_'+mode] for n in (PAIRS if mode=='js' else ARMS)]
def plate(records,mode):
    cmap=LinearSegmentedColormap.from_list(mode,PALETTE[mode])
    norm=Normalize(*LIMIT[mode],clip=True)
    fig=plt.figure(figsize=(12,10.75),dpi=180,facecolor='#ffffff')
    text=lambda x,y,t,s,**kw:fig.text(x,y,t,size=s,color=kw.pop('c','#192c40'),va='center',**kw)
    text(.045,.961,'HALLO     /     LIP CROSS-ATTENTION                                        TH1KH    ·    DEV 8     /     0036  +  0077',10,c='#297274',weight='bold')
    text(.045,.915,title[mode],20,weight='bold')
    text(.045,.872,'16~31번 프레임과 확산 인덱스 8·16·24·32의 평균     /     흰 점선은 입 주변 마스크     /     수치는 마스크 내부 평균',11,c='#455d6c')
    for i,k in enumerate(CLIPS):
        x=records[k]; m=x['mask']
        img=plt.imread(D/f'{k}-C-frame23.png')
        y=.520-.345*i
        text(.05,y+.169,k,13,weight='bold',c='#186c70',ha='left')
        for j,field in enumerate(triple(x,mode)):
            z=field.mean((0,1))
            X=.131+.285*j
            if i==0:text(X+.134,.825,headers[mode][j],13,ha='center',weight='bold')
            ax=fig.add_axes([X,y,.267,.298])
            ax.imshow(img,extent=(0,64,64,0))
            alpha=.24+.6*norm(z) if mode!='delta' else .12+.77*np.sqrt(np.abs(2*norm(z)-1))
            ax.imshow(z,extent=(0,64,64,0),cmap=cmap,norm=norm,interpolation='bilinear',alpha=alpha)
            for col,lw,ls in [('#14203a',1.65,'solid'),('#ffffff',1.15,(0,(2.5,2)))]:
                ax.contour(np.arange(64)+.5,np.arange(64)+.5,m.astype(float),[.5],colors=col,linewidths=lw,linestyles=[ls])
            ax.set_axis_off()
            val=z[m].mean()
            label=f'{val:+.5f}' if mode=='delta' else f'{val:.5f}'
            ax.text(.04,.045,label,transform=ax.transAxes,fontsize=12,color='white',weight='bold',
                    bbox={'boxstyle':'round,pad=0.35','facecolor':'#112334','alpha':.91,'edgecolor':'none'})
    text(.045,.124,key[mode],10,weight='bold')
    ax=fig.add_axes([.53,.113,.42,.018])
    bar=fig.colorbar(plt.cm.ScalarMappable(norm,cmap),cax=ax,orientation='horizontal',
                     ticks=np.linspace(*LIMIT[mode],5 if mode!='peak' else 3),format='%.3f')
    bar.outline.set_visible(False)
    ax.tick_params(length=0,labelsize=9,colors='#405c71',pad=4)
    text(.045,.066,'각 행에 원음 영상의 23번 프레임을 공통 배경으로 사용했습니다. 지도는 16개 층·8개 헤드에서 마스크를 곱하기 전에 측정했습니다.',10,c='#46586b')
    text(.045,.035,'두 클립에 같은 색 범위를 적용했습니다. 64 × 64 격자의 밝기만으로 영상이 달라진 원인을 판단할 수는 없습니다.',10,c='#46586b')
    fig.savefig(D/f'{mode}.png',dpi=175)
    plt.close(fig)
if __name__=='__main__':
    data={k:arr(k) for k in CLIPS}
    for mode in headers:plate(data,mode)
