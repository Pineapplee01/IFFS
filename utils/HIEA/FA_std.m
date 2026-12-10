function [ N,trace ,wucha] = FA_std( pop,inter,iter_max,optimum,fun )
%   萤火虫算法
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
[px,D]=size(pop);
alpha=0.1;%初始随机化参数
betamin=0.2;%beta
gamma=0.9;%光吸收系数
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
objvalue=scal_objvalue(fun,pop);%目标函数值
[bestvalue,~]=min(objvalue);
gen=1;
N=1;
trace(gen)=bestvalue;
wucha(gen)=bestvalue-optimum;
wu=0.01;
while gen<iter_max
    if wucha(gen)>wu%当误差大于收敛条件时，N+1，统计达到收敛条件时的迭代次数
        N=N+1;
    end
    gen=gen+1;
    pop=fa_move(px,D,pop,objvalue,alpha,betamin,gamma,inter);%向较优值方向移动
    objvalue=scal_objvalue(fun,pop);%计算目标函数值
    [bestvalue0,~]=min(objvalue);
    if bestvalue0<bestvalue%更新当前最优解
        bestvalue=bestvalue0;
    end
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
       
end
end

function newpop=fa_move(px,D,pop,objvalue,alpha,betamin,gamma,inter)%向较优值方向移动
scale=inter(2,:)-inter(1,:);%每个维度的范围大小
r=(pop.^2*ones(size(pop'))+ones(size(pop))*(pop').^2-2*(pop*pop'));%计算个体之间的距离
r=sqrt(r);%
for i=1:px
    for j=1:px
        if objvalue(i)>objvalue(j)%向光强方向移动
            beta0=1;
            beta=(beta0-betamin)*exp(-gamma*r(i,j).^2)+betamin;
            tmpf=alpha.*(rand(1,D)-0.5).*scale;
            pop(i,:)=pop(i,:).*(1-beta)+pop(j,:).*beta+tmpf;
        end
    end
end
pop=min(pop,inter(2,:));
newpop=max(pop,inter(1,:));
end

function objvalue=scal_objvalue(fun,pop)
 objvalue=feval(fun,pop);%列向量
end




        

