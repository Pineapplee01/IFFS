function [ N,trace,wucha] = DE_std(pop,inter,iter_max,optimum,fun)
%差分进化算法
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
[px,~]=size(pop);%种群大小
F=0.9;%差分向量的放大系数
CR=0.5;%交叉控制参数
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
objvalue=scal_objvalue(fun,pop);%目标函数值
[bestvalue,y]=min(objvalue);
trace(1)=bestvalue;
wucha(1)=bestvalue-optimum;
bestx=pop(y,:);
mutationStrategy=1;%变异策略
crossStrategy=1;%交叉策略
N=1;
gen=1;
wu=0.01;%收敛精度
while gen<iter_max
    if wucha(gen)>wu%当误差大于收敛条件时，N+1，统计达到收敛条件时的迭代次数
        N=N+1;
    end
    gen=gen+1;
    newpop=mutation(pop,bestx,F,mutationStrategy);%变异操作
    newpop=crossover(pop,newpop,CR,crossStrategy);%交叉操作
    newpop=max(newpop,inter(1,:));%限制其边界，防止跳出可行域
    newpop=min(newpop,inter(2,:));
    objvaluenewpop=scal_objvalue(fun,newpop);%计算目标函数值
    for i=1:px%更新种群
        if objvaluenewpop(i)<=objvalue(i)
            pop(i,:)=newpop(i,:);
            objvalue(i)=objvaluenewpop(i);
        end
    end
    [bestvalue,y]=min(objvalue);
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
    bestx=pop(y,:);    
end
end

function V=mutation(X,bestX,F,mutationStrategy)%变异操作
[NP,D]=size(X);
V=zeros(NP,D);
for i=1:NP
    %在[1 NP]中产生nrandI个互不相等的随机数，且与i皆不相等
    nrandI=5;
    r=randi([1,NP],1,nrandI);
    equalr=zeros(1,nrandI);
    for j=1:nrandI
    equalr(j)=sum(r==r(j));
    end
    equali=sum(r==i);
    equalval=sum(equalr)+equali;
    while(equalval>nrandI)%若满足条件，重新随机生成新的互不相等的整数
        r=randi([1,NP],1,nrandI);
        for j=1:nrandI
        equalr(j)=sum(r==r(j));
        end
        equali=sum(r==i);
        equalval=sum(equalr)+equali;
    end
    switch mutationStrategy%五种变异策略
        case 1
            %mutationStrategy=1:DE/rand/1;
            V(i,:)=X(r(1),:)+F*(X(r(2),:)-X(r(3),:));
        case 2
            %mutationStrategy=2:DE/best/1;
            V(i,:)=bestX+F*(X(r(1),:)-X(r(2),:));
        case 3
            %mutationStrategy=3:DE/rand-to-best/1;
            V(i,:)=X(i,:)+F*(bestX-X(i,:))+F*(X(r(1),:)-X(r(2),:));
        case 4
            %mutationStrategy=4:DE/best/2;
            V(i,:)=bestX+F*(X(r(1),:)-X(r(2),:))+F*(X(r(3),:)-X(r(4),:));
        case 5
            %mutationStrategy=5:DE/rand/2;
            V(i,:)=X(r(1),:)+F*(X(r(2),:)-X(r(3),:))+F*(X(r(4),:)-X(r(5),:));
        otherwise
            error('没有所指定的变异策略，请重新设定mutationStrategy的值');
    end 
end
end

function U=crossover(X,V,CR,crossStrategy)%交叉操作
[NP,Dim]=size(X);
U= zeros(NP,Dim);
switch crossStrategy%两种交叉策略
    %crossStrategy=1:binomial crossover
    case 1
        for i=1:NP
            jRand=floor(rand*Dim);%由于jRand要在[0,1)*Dim中取值，故而用floor
            for j=1:Dim
                if rand<CR||j==jRand
                    U(i,j)=V(i,j);
                else
                    U(i,j)=X(i,j);
                end     
            end    
        end
    %crossStrategy=2:Exponential crossover
    case 2
        for i=1:NP
            j=floor(rand*Dim);%由于j在[0,1)*Dim中取值，故而用floor
            L=0;
            U=X;
            U(i,j)=V(i,j);
            j=mod(j+1,D);
            L=L+1;
            while(rand<CR&&L<Dim)
                U(i,j)=V(i,j);
                j=mod(j+1,D);
                L=L+1;
            end
        end
    otherwise
        error('没有所指定的交叉策略，请重新设定crossStrategy的值');
end
end


function objvalue=scal_objvalue(fun,pop)
 objvalue=feval(fun,pop);%列向量
end


