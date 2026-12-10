function [N,trace,wucha,qianyilv] = GA_HIEA(pop,inter,iter_max,optimum,fun )
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
[~,D]=size(inter);
[px,~]=size(pop);
ggap=0.9;%选择概率
pc=0.9;%交叉概率
pm=0.01;%变异概率
objvalue=scal_objvalue(fun,pop);%%计算目标函数值
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
qianyilv=zeros(iter_max,1);%初始化矩阵保存每一代采样个数
bestfitpeople=zeros(iter_max,D);%初始化矩阵保存每一代最优值对应的位置
poprecord =zeros(iter_max*px,D+1);%初始化矩阵，保存每一代总的历史个体
poprecord1=[];%初始化矩阵，保存精英空间的历史个体
poprecord(1:px,:)=[objvalue,pop];
[bestvalue,y]=min(objvalue);
gen=1;
N=1;
bestfitpeople(gen,:)=pop(y,:);
trace(gen)=bestvalue;
wucha(gen)=bestvalue-optimum;
suminter=sum(inter(2,:)-inter(1,:));%计算所有维度的可行域之和
if ceil(suminter/(D*10))>10%当每个维度的平均可行域大小的十分之一还大于10时
    b=10+D;%设置连续的迭代次数的大小，以判断最优值变化是否趋于稳定
else
    b=ceil(suminter/(D*10))+D;%向上取整，计算b
end
k=10;%近邻数
wu=0.01;%收敛精度
while gen<b
   if wucha(gen)>wu%当误差大于收敛条件时，N+1，统计达到收敛条件时的迭代次数
        N=N+1;
   end
    gen=gen+1;
    [pop,objvalue]=GA(pop,objvalue,inter,pc,pm,ggap,fun);%基本遗传算法
    [pop,objvalue,qianyilv(gen,1)]=caiyfun(poprecord(1:(gen-1)*px,2:end),pop,objvalue,k,inter,bestfitpeople(1:gen-1,:),fun);%采样迁移
    poprecord((gen-1)*px+1:gen*px,:) = [objvalue,pop];%记录历史样本
    [bestvalue,y]=min(objvalue);%记录最小目标值及其索引
    bestfitpeople(gen,:)=pop(y,:);%记录最好个体所在位置
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
end
pop2=pop;%将种群pop赋给种群pop2,视为普通层群体
objvalue2=objvalue;
while gen<iter_max
    if wucha(gen)>wu%当误差大于收敛条件时，N+1，统计达到收敛条件时的迭代次数
        N=N+1;
    end
    gen=gen+1;
    [ppx,~]=size(pop2);%普通层群体包含的个体数
    if ppx~=0%普通层不为空
        if ppx==px
            if (trace(gen-b,1)-trace(gen-1,1))<0.5%若全为普通层个体时，当一定迭代次数范围内的最优值变化小于某个极小的数时
                c=gen-1;%达到较为稳定的迭代阶段
                pop1=[];%保存精英层的个体
                objvalue1=[];%精英层个体的目标值
                inter1=repmat(bestfitpeople(gen-1,:),2,1);%初始化精英空间
                inter1(1,:)=max(inter1(1,:)-0.1,inter(1,:));
                inter1(2,:)=min(inter1(2,:)+0.1,inter(2,:));
                ppx0=[];
                for i=1:ppx%将属于精英空间的普通层个体划分给精英层
                    if sum(pop2(i,:)-inter1(1,:))>=0 && sum(inter1(2,:)-pop2(i,:))>=0
                        po=[pop1;pop2(i,:)];
                        pop1=po;
                        objvalue1o=[objvalue1;objvalue2(i)];
                        objvalue1=objvalue1o;
                        ppx0o=[ppx0,i];
                        ppx0=ppx0o;
                    end
                end
                pop2(ppx0,:)=[];%更新普通层
                objvalue2(ppx0,:)=[];
                poprecord1o=[poprecord1;pop1];
                poprecord1=poprecord1o;
            end
        else
            if trace(gen-1,1)~=trace(gen-2,1)%处于分层状态时，如果当前最优解发生变化，更新精英空间
                inter1(1,:)=min(bestfitpeople(gen-1,:),inter1(1,:));
                inter1(2,:)=max(bestfitpeople(gen-1,:),inter1(2,:));
                inter1(1,:)=max(inter1(1,:)-0.1,inter(1,:));
                inter1(2,:)=min(inter1(2,:)+0.1,inter(2,:));
                ppx0=[];
                for i=1:ppx%更新精英层和普通层
                    if sum(pop2(i,:)-inter1(1,:))>=0 && sum(inter1(2,:)-pop2(i,:))>=0
                      po=[pop1;pop2(i,:)];
                        pop1=po;
                        objvalue1o=[objvalue1;objvalue2(i)];
                        objvalue1=objvalue1o;
                        ppx0o=[ppx0,i];
                        ppx0=ppx0o; 
                    end      
                end
                pop2(ppx0,:)=[];
                objvalue2(ppx0,:)=[];
                poprecord1o=[poprecord1;pop1];
                poprecord1=poprecord1o;
                inter2=inter1;
            end
        end
    end
    [ppx,~]=size(pop2);
    if ppx==1  %若普通层只剩一个个体，将其划给精英层，并将精英空间扩大为整个可行域     
            h1=[pop1;pop2];
            h2=[objvalue1;objvalue2];
            pop1=h1;
            inter1=inter;
            pop2=[];
            objvalue1=h2;
           
    end
    [ppx,~]=size(pop2);%普通层的个体数目
    if ppx==px%如果全为普通层
        [pop2,objvalue2]=GA(pop2,objvalue2,inter,pc,pm,ggap,fun);%基本遗传操作
        [pop2,objvalue2,qianyilv(gen,1)]=caiyfun(poprecord(1:(gen-1)*px,2:end),pop2,objvalue2,k,inter,bestfitpeople(1:gen-1,:),fun);%采样并迁移
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue2,pop2];
        [bestvalue,y]=min(objvalue2);
        bestfitpeople(gen,:)=pop2(y,:);
        trace(gen)=bestvalue;
        wucha(gen)=bestvalue-optimum;   
    elseif ppx==0%若全为精英层
        if trace(gen-1,1)~=trace(gen-2,1)%若当前最优解变化，计算新的精英空间
            inter2(1,:)=min(bestfitpeople(gen-1,:),bestfitpeople(gen-2,:));
            inter2(2,:)=max(bestfitpeople(gen-1,:),bestfitpeople(gen-2,:));
            inter2(1,:)=max(inter2(1,:)-0.1,inter(1,:));
            inter2(2,:)=min(inter2(2,:)+0.1,inter(2,:));  
        end
        [pop1,objvalue1]=GA(pop1,objvalue1,inter1,pc,pm,ggap,fun);%对精英层进行基本遗传操作及采样、迁移等
        [pop1,objvalue1,qianyilv(gen,1)]=caiyfun(poprecord1,pop1,objvalue1,k,inter2,bestfitpeople(c:gen-1,:),fun);
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue1,pop1];
        poprecord1o = [poprecord1;pop1];
        poprecord1=poprecord1o;
        [bestvalue,y]=min(objvalue1);
        bestfitpeople(gen,:)=pop1(y,:);
        trace(gen)=bestvalue;
        wucha(gen)=bestvalue-optimum;
    else%若精英层和普通层全不为空，对精英层和普通层分别进行基本的遗传操作，以及采样、迁移操作
        [pop1,objvalue1]=GA(pop1,objvalue1,inter1,pc,pm,ggap,fun);
        [pop1,objvalue1,qianyilv1]=caiyfun(poprecord1,pop1,objvalue1,k,inter1,bestfitpeople(c:gen-1,:),fun);
        [pop2,objvalue2]=GA(pop2,objvalue2,inter,pc,pm,ggap,fun);
        [pop2,objvalue2,qianyilv2]=caiyfun(poprecord(1:(gen-1)*px,2:end),pop2,objvalue2,k,inter,bestfitpeople(1:gen-1,:),fun);
        pop=[pop1;pop2];
        objvalue=[objvalue1;objvalue2];
        qianyilv(gen,:)=qianyilv1+qianyilv2;
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue,pop];
        poprecord1o = [poprecord1;pop1];
        poprecord1=poprecord1o;
        [bestvalue,y]=min(objvalue);
        bestfitpeople(gen,:)=pop(y,:);
        trace(gen)=bestvalue;
        wucha(gen)=bestvalue-optimum;
    end    
end

end

function objvalue=scal_objvalue(fun,pop)
 objvalue=feval(fun,pop);%列向量
end

function [newpop,objvalue,n]=caiyfun(poprecord,pop,objvalue,k,inter,tacebest,fun)%采样迁移操作
[px,py]=size(pop);
if px>=4%若群体数大于4，则进行采样及迁移操作
    tacebest=unique(tacebest,'rows');%对种群历史最优解去重
    poprecord=unique(poprecord,'rows');%对历史样本去重
    n=randi([2,floor(px/2)]);%随机产生一个2到px/2的整数
    if rem(n,2)~=0%若n为奇数，则+1
        n=n+1;
    end
    p=1000;%设置空间布点数
    interlen=inter(2,:)-inter(1,:);
    interlen=repmat(interlen,p,1);
    intermin=repmat(inter(1,:),p,1);
    newp=rand(p,py).*interlen+intermin;%在指定的空间随机产生p个个体
    [h1,~]=size(tacebest);
    [h2,~]=size(poprecord);
    distance=(newp.^2*ones(size(poprecord'))+ones(size(newp))*(poprecord').^2-2*newp*poprecord');%计算p个个体与历史个体之间的距离
    distanceb=(newp.^2*ones(size(tacebest'))+ones(size(newp))*(tacebest').^2-2*newp*tacebest');%计算p个个体与历史最优点之间的距离
    if h1<k%若去重后的历史最优点小于k近邻的k
        if h2>k%若去重后的历史样本点大于k
            distancess=zeros(p,k);
            max1=max(max(distance));
            for j=1:k%分别得到p个点的k近邻距离
                [x1,y1]=min(distance,[],2);
                distancess(:,j)=x1;
                c=(1:p)';
                d=sub2ind(size(distance),c,y1);
                distance(d)=distance(d)+max1;
            end
            
        else
            distancess=distance;%否则等于样本到每个历史点的距离
        end
        distances=sum(distancess,2);%计算到满足近邻条件的到历史样本的距离和
        distancesb=sum(distanceb,2);%计算到满足近邻条件的到历史最优样本的距离和
    else
        distancess=zeros(p,k);
        distancessb=zeros(p,k);
        max1=max(max(distance));
        max2=max(max(distanceb));
        for j=1:k
            [x1,y1]=min(distance,[],2);
            [x2,y2]=min(distanceb,[],2);
            distancess(:,j)=x1;%依次取每行最小值
            distancessb(:,j)=x2;
            c=(1:p)';
            d1=sub2ind(size(distance),c,y1);%计算每行距离最小值的下标
            d2=sub2ind(size(distanceb),c,y2);
            distance(d1)=distance(d1)+max1;%将下标对应的元素加上矩阵中最大的值，使其不再取到
            distanceb(d2)=distanceb(d2)+max2;
        end
        distances=sum(distancess,2);%计算到满足近邻条件的到历史样本的距离和
        distancesb=sum(distancessb,2);%计算到满足近邻条件的到历史最优样本的距离和
    end
    m=1:px;
    x0=[distances,newp];
    x0=sortrows(x0,-1);%将距离按从大到小排序
    x00=[distancesb,newp];
    x00=sortrows(x00,1);%从小到大排序
    pop0=[objvalue,m',pop];
    pop0=sortrows(pop0,-1);%将矩阵按照目标值所在列从大到小排序
    pop0(1:n/2,3:end)=x0(1:n/2,2:end);%迁移稀疏样本以替换较差的个体
    pop0(n/2+1:n,3:end)=x00(1:n/2,2:end);%迁移最优解近邻样本以替换较差的个体
    pop0=sortrows(pop0,2);%还原矩阵顺序
    newpop=pop0(:,3:end);%得到新的种群
    objvalue=scal_objvalue(fun,newpop);%计算目标函数值
else
    newpop=pop;
    n=0;
end
end


function [pop,objvalue]=GA(pop,objvalue,inter,pc,pm,ggap,fun)
fitnv=sranking(objvalue);
    newpop=sselect(pop,fitnv,ggap);%选择操作
    newpop=srecombin(newpop,pc);%交叉操作
    newpop=smut(newpop,pm,inter);%,poplabel,N);%变异操作
    objvalue0=scal_objvalue(fun,newpop);
    [pop,objvalue]=sreins(pop,newpop,objvalue,objvalue0);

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






