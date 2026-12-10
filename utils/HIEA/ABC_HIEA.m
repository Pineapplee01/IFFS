function [N,trace,wucha,qianyilv] = ABC_HIEA( pop,inter,iter_max,optimum,fun )
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
[~,D]=size(inter);
[NP,~]=size(pop);
FoodNumber=NP/2; %食物的数量，为采蜜蜂的数量
limit=NP/2;%限度，超过这个限度没有更新采蜜蜂变成侦查蜂
px=FoodNumber;
trail=zeros(1,FoodNumber);
foods=pop(1:FoodNumber,:);%种群：采蜜蜂+观察蜂
objvalue=scal_objvalue(fun,foods);%目标函数值
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
qianyilv=zeros(iter_max,1);%初始化矩阵保存每一代采样个数
bestfitpeople=zeros(iter_max,D);%初始化矩阵保存每一代最优值对应的位置
poprecord =zeros(iter_max*px,D+1);%初始化矩阵，保存每一代总的历史个体
poprecord1=[];%初始化矩阵，保存精英空间的历史个体
poprecord(1:px,:)=[objvalue,foods];
[bestvalue,y]=min(objvalue);
gen=1;
N=1;
bestfitpeople(gen,:)=foods(y,:);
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
    [foods,objvalue,trail]=ABC(foods,objvalue,inter,fun,trail,limit);%基本的人工蜂群操作
    [foods,objvalue,qianyilv(gen,1)]=caiyfun(poprecord(1:(gen-1)*px,2:end),foods,objvalue,k,inter,bestfitpeople(1:gen-1,:),fun);%采样迁移
    [bestvalue0,y]=min(objvalue);
    if bestvalue0<bestvalue%更新当前最优解
        bestvalue=bestvalue0;
        bestfitpeople(gen,:)=foods(y,:);
    else
        bestfitpeople(gen,:)=bestfitpeople(gen-1,:);
    end
    poprecord((gen-1)*px+1:gen*px,:) = [objvalue,foods];
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
end
pop2=foods;%将种群pop赋给种群pop2,视为普通层群体
objvalue2=objvalue;
trail2=trail;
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
                trail1=[];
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
                        trailo=[trail1,trail(i)];
                        trail1=trailo;
                        ppx0o=[ppx0,i];
                        ppx0=ppx0o;
                    end
                end
                pop2(ppx0,:)=[];%更新普通层
                objvalue2(ppx0,:)=[];
                trail2(ppx0)=[];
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
                        trailo=[trail1,trail(i)];
                        trail1=trailo;
                        ppx0o=[ppx0,i];
                        ppx0=ppx0o;
                    end
                end
                pop2(ppx0,:)=[];
                objvalue2(ppx0,:)=[];
                trail2(ppx0)=[];
                poprecord1o=[poprecord1;pop1];
                poprecord1=poprecord1o;
                inter2=inter1;
            end
        end
    end
    [ppx,~]=size(pop2);
    if ppx==1    %若普通层只剩一个个体，将其划给精英层，并将精英空间扩大为整个可行域
        h1=[pop1;pop2];
        h2=[objvalue1;objvalue2];
        h3=[trail1,trail2];
        trail1=h3;
        pop1=h1;
        inter1=inter;
        pop2=[];
        objvalue1=h2;
    end
    [ppx,~]=size(pop2);%普通层的个体数目
    if ppx==px%如果全为普通层
        [pop2,objvalue2,trail2]=ABC(pop2,objvalue2,inter,fun,trail2,limit);%基本的人工蜂群操作
        [pop2,objvalue2,qianyilv(gen,1)]=caiyfun(poprecord(1:(gen-1)*px,2:end),pop2,objvalue2,k,inter,bestfitpeople(1:gen-1,:),fun);%采样迁移
        [bestvalue0,y]=min(objvalue2);
        if bestvalue0<bestvalue%更新当前最优解
            bestvalue=bestvalue0;
            bestfitpeople(gen,:)=pop2(y,:);
        else
            bestfitpeople(gen,:)=bestfitpeople(gen-1,:);
        end
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue2,pop2];
        trace(gen)=bestvalue;
        wucha(gen)=bestvalue-optimum;
    elseif ppx==0%若全为精英层
        if trace(gen-1,1)~=trace(gen-2,1)%若当前最优解变化，计算新的精英空间
            inter2(1,:)=min(bestfitpeople(gen-1,:),bestfitpeople(gen-2,:));
            inter2(2,:)=max(bestfitpeople(gen-1,:),bestfitpeople(gen-2,:));
            inter2(1,:)=max(inter2(1,:)-0.1,inter(1,:));
            inter2(2,:)=min(inter2(2,:)+0.1,inter(2,:));
        end
        [pop1,objvalue1,trail1]=ABC(pop1,objvalue1,inter1,fun,trail1,limit);%对精英层进行基本的人工蜂群操作及采样、迁移等
        [pop1,objvalue1,qianyilv(gen,1)]=caiyfun(poprecord1,pop1,objvalue1,k,inter2,bestfitpeople(c:gen-1,:),fun);
        [bestvalue0,y]=min(objvalue1);
        if bestvalue0<bestvalue
            bestvalue=bestvalue0;
            bestfitpeople(gen,:)=pop1(y,:);
        else
            bestfitpeople(gen,:)=bestfitpeople(gen-1,:);
        end
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue1,pop1];
        poprecord1o= [poprecord1;pop1];
        poprecord1=poprecord1o;
        trace(gen)=bestvalue;
        wucha(gen)=bestvalue-optimum;
    else%若精英层和普通层全不为空，对精英层和普通层分别进行基本的人工蜂群操作，以及采样、迁移操作
        [pop1,objvalue1,trail1]=ABC(pop1,objvalue1,inter1,fun,trail1,limit);
        [pop2,objvalue2,trail2]=ABC(pop2,objvalue2,inter,fun,trail2,limit);
        [pop1,objvalue1,qianyilv1]=caiyfun(poprecord1,pop1,objvalue1,k,inter1,bestfitpeople(c:gen-1,:),fun);
        [pop2,objvalue2,qianyilv2]=caiyfun(poprecord(1:(gen-1)*px,2:end),pop2,objvalue2,k,inter,bestfitpeople(1:gen-1,:),fun);
        pop=[pop1;pop2];
        objvalue=[objvalue1;objvalue2];
        qianyilv(gen,:)=qianyilv1+qianyilv2;
        poprecord((gen-1)*px+1:gen*px,:) = [objvalue,pop];
        poprecord1o=[poprecord1;pop1];
        poprecord1=poprecord1o;
        [bestvalue0,y]=min(objvalue);
        if bestvalue0<bestvalue
            bestvalue=bestvalue0;
            bestfitpeople(gen,:)=pop(y,:);
        else
            bestfitpeople(gen,:)=bestfitpeople(gen-1,:);
        end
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

function [pop,objvalue,trial]=ABC(foods,objvalue,inter,fun,trial,limit)%基本的人工蜂群操作
[FoodNumber,D]=size(foods);
sol=foods;
for i=1:FoodNumber
    Param2Change=fix(rand*D)+1;%向0方向取整%随机选取一列作为变化列
    neighbour=fix(rand*FoodNumber)+1;%随机选取邻域蜂
    if FoodNumber~=1
        while(neighbour==i)%若随机选择的领域等于当前个体
            neighbour=fix(rand*(FoodNumber))+1;%重新选择
        end
    end
    sol(i,:)=foods(i,:);
    sol(i,Param2Change)=foods(i,Param2Change)+(foods(i,Param2Change)-foods(neighbour,Param2Change))*(rand-0.5)*2;%产生新的蜜源
    sol(i,:)=min(sol(i,:),inter(2,:));
    sol(i,:)=max(sol(i,:),inter(1,:));
    objvalsol=scal_objvalue(fun,sol(i,:));
    if (objvalsol<objvalue(i)) %更新蜂群
        foods(i,:)=sol(i,:);
        objvalue(i)=objvalsol;
        trial(i)=0;
    else
        trial(i)=trial(i)+1; %/*if the solution i can not be improved, increase its trial counter*/
    end
end
fitavlue=ranking(objvalue(1:FoodNumber,1));
prob=(0.9.*fitavlue./max(fitavlue))+0.1;
i=1;
t=0;
while(t<FoodNumber)
    t=t+1;
    if(rand<prob(i))
        Param2Change=fix(rand*D)+1;%向下取整
        neighbour=fix(rand*FoodNumber)+1;
        if FoodNumber~=1
            while(neighbour==i)%若选取的领域等于当前个体，重新选取
                neighbour=fix(rand*FoodNumber)+1;
            end
        end
        sol(i,:)=foods(i,:);
        sol(i,Param2Change)=foods(i,Param2Change)+(foods(i,Param2Change)-foods(neighbour,Param2Change))*(rand-0.5)*2;
        sol(i,:)=min(sol(i,:),inter(2,:));%限制边界
        sol(i,:)=max(sol(i,:),inter(1,:));
        objvalsol=scal_objvalue(fun,sol(t,:));
        if (objvalue(i)>objvalsol) %/*If the mutant solution is better than the current solution i, replace the solution with the mutant and reset the trial counter of solution i*/
            foods(i,:)=sol(i,:);
            objvalue(i)=objvalsol;
            trial(i)=0;
        else
            trial(i)=trial(i)+1; %/*if the solution i can not be improved, increase its trial counter*/
        end
    end
    i=i+1;
    if i==FoodNumber+1
        i=1;
    end
end
[x1,y1]=max(trial);
if(x1>limit)%若连续未变化次数大于限制，变为侦查蜂，随机产生一个新的蜜源去替换当前蜜源
    foods(y1,:)=(inter(2,:)-inter(1,:)).*rand(1,D)+inter(1,:);
    objvalue(y1)=scal_objvalue(fun,foods(y1,:));%计算侦查蜂位置适应度
end
pop=foods;
end










