function [ N,trace,wucha] = GA_std(pop,inter,iter_max,optimum,fun)%基本遗传算法
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
ggap=0.9;%选择概率
pc=0.9;%交叉概率
pm=0.01;%变异概率
objvalue=scal_objvalue(fun,pop);%计算目标函数值
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
[bestvalue,~]=min(objvalue);%计算最小值，即最优
gen=1;%迭代次数
N=1;%
trace(gen)=bestvalue;
wucha(gen)=bestvalue-optimum;
wu=0.01;
while gen<iter_max
    if wucha(gen)>wu%当误差大于收敛条件时，N+1，统计达到收敛条件时的迭代次数
        N=N+1;
    end
    gen=gen+1;
    fitnv=sranking(objvalue);%计算适应度值
    newpop=sselect(pop,fitnv,ggap);%选择操作
    newpop=srecombin(newpop,pc);%交叉操作
    newpop=smut(newpop,pm,inter);%,poplabel,N);%变异操作
    objvalue0=scal_objvalue(fun,newpop);%计算目标值
    [pop,objvalue]=sreins(pop,newpop,objvalue,objvalue0);%更新种群
    [bestvalue,~]=min(objvalue);
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
     
end
end


function objvalue=scal_objvalue(fun,pop)
 objvalue=feval(fun,pop);%列向量
end

function fitnv = sranking( objvalue )%排序法计算适应度值
sp=2;
[px,~]=size(objvalue);
a=randperm(px);
a=sort(a);%产生1：px的整数序列
objvalue=[objvalue,a'];
fitnv=2-sp+2*(sp-1)*((a'-1)/(px-1));%计算适应度值
objvalue=sortrows(objvalue,-1);%对矩阵以第一列进行从大到小排序
    temp=[objvalue(:,2),fitnv];
    temp=sortrows(temp,1);%%对矩阵以第一列进行从小到大排序
    fitnv=temp(:,2);%

end

function [ newpop ] = sselect( pop,fitnv,gga )%轮盘赌法选择个体
[px,py]=size(pop);
totalfit=sum(fitnv);
p_fitvalue=fitnv/totalfit;
p_fitvalue=cumsum(p_fitvalue);%概率求和排序
ms=sort(rand(px,1));%随机产生px个数，并从小到大排序
fitin=1;
newin=1;
y=floor(px*gga);%需要选择个体数
newpop=zeros(y,py);
while newin<=y
    if ms(newin)<p_fitvalue(fitin)%若产生的随机数小于对应位置求和概率
        newpop(newin,:)=pop(fitin,:);%选取个体
        newin=newin+1;
    else
        fitin=fitin+1;%否则判断下一个个体
    end
end
end

function [ newpop ] = srecombin( pop,pc )%交叉操作
[px,py]=size(pop);
a=randperm(px);%产生1到px不重复的随机整数序列
pop=[pop,a'];
pop=sortrows(pop,py+1);%对矩阵按最后一列进行从小到大排序，打乱个体顺序
pop=pop(:,1:py);
newpop=zeros(px,py);
for i=1:2:px-1%对个体进行判断
    if(rand<pc)%若产生的随机数小于交叉概率，则进行交叉操作
        cpoint=rand;%随机产生一个小数
        newpop(i,:)=cpoint*pop(i,:)+(1-cpoint)*pop(i+1,:);%生成新的个体
        newpop(i+1,:)=cpoint*pop(i+1,:)+(1-cpoint)*pop(i,:); 
    else
        newpop(i,:)=pop(i,:);
        newpop(i+1,:)=pop(i+1,:);
    end
end
end

function [ newpop ] = smut( pop,pm,inter )%变异操作
[px,py]=size(pop);
newpop=pop;
for i=1:px
    for j=1:py
        if rand<pm%若产生的随机数小于变异概率，则发生变异
            newpop(i,j)=pop(i,j)+randn;%高斯变异
            newpop(i,j)=max(min(newpop(i,j),inter(2,j)),inter(1,j));%判断变异点是否在可行域，即限制变异范围
            
        end
    end
end
end

function [ pop,objvalue ] = sreins( pop,newpop,objvalue,objvalue0 )%更新种群
npop=[objvalue,pop];
npop=sortrows(npop,1);
nnewpop=[objvalue0,newpop];
[x,~]=size(pop);%种群pop中个体的个数
[y,~]=size(newpop);%种群newpop中个体的个数
nnewpop=[nnewpop;npop(1:x-y,:)];%将父代pop中的前x-y个优良个体保留到种群newpop中
pop=nnewpop(:,2:end);
objvalue=nnewpop(:,1);

end



