function [ N,trace,wucha ] = ABC_std(pop,inter,iter_max,optimum,fun )
%  人工蜂群法
%pop为初始种群，inter：可行域 iter_max：最大迭代次数，optimum：真实全局最小值， fun：函数，输入形式例如：(pop,inter,iter_max,optimum,'函数名')
[~,D]=size(inter);
[NP,~]=size(pop);
FoodNumber=NP/2; %食物的数量，为采蜜蜂的数量
limit=NP/2; %限度，超过这个限度没有更新采蜜蜂变成侦查蜂
foods=pop(1:FoodNumber,:);%种群：采蜜蜂+观察蜂
trace=zeros(iter_max,1);%初始化矩阵保存每一代最优目标值
wucha=zeros(iter_max,1);%初始化矩阵保存每一代最优值与真实值之间的误差
objvalue=scal_objvalue(fun,foods);%目标函数值
trial=zeros(1,FoodNumber);
sol=foods;
[bestvalue,~]=min(objvalue);
gen=1;
N=1;
trace(gen)=bestvalue;
wucha(gen)=bestvalue-optimum;
wu=0.01;%收敛精度
while gen<iter_max
    if wucha(gen)>wu
        N=N+1;
    end
    gen=gen+1;
    for i=1:FoodNumber
        Param2Change=fix(rand*D)+1;%向0方向取整%随机选取一列作为变化列
        neighbour=fix(rand*FoodNumber)+1;%随机选取邻域蜂
        while(neighbour==i)%若选取的领域等于当前个体，重新选取
            neighbour=fix(rand*(FoodNumber))+1;
        end;
        sol(i,:)=foods(i,:);
        sol(i,Param2Change)=foods(i,Param2Change)+(foods(i,Param2Change)-foods(neighbour,Param2Change))*(rand-0.5)*2;%产生新的蜜源
        sol(i,:)=min(sol(i,:),inter(2,:));%限制边界
        sol(i,:)=max(sol(i,:),inter(1,:));
        objvalsol=scal_objvalue(fun,sol(i,:));%计算目标函数值
        if (objvalsol<objvalue(i)) %更新蜂群
            foods(i,:)=sol(i,:);
            objvalue(i)=objvalsol;
            trial(i)=0;
        else
            trial(i)=trial(i)+1; %/*if the solution i can not be improved, increase its trial counter*/
        end
    end
    fitavlue=ranking(objvalue(1:FoodNumber,1));%计算适应度值
    prob=(0.9.*fitavlue./max(fitavlue))+0.1;%概率
    i=1;
    t=0;
    while(t<FoodNumber)
        t=t+1;
        if(rand<prob(i))
            Param2Change=fix(rand*D)+1;%随机产生一个维度
            neighbour=fix(rand*FoodNumber)+1;
            while(neighbour==i)%%若选取的领域等于当前个体，重新选取
                neighbour=fix(rand*FoodNumber)+1;
            end;
            sol(i,:)=foods(i,:);
            sol(i,Param2Change)=foods(i,Param2Change)+(foods(i,Param2Change)-foods(neighbour,Param2Change))*(rand-0.5)*2;
            sol(i,:)=min(sol(i,:),inter(2,:));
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
    if(x1>limit)%若大于限制，则变为侦察蜂
        foods(y1,:)=(inter(2,:)-inter(1,:)).*rand(1,D)+inter(1,:);%随机产生一个新的个体去替换该个体
        objvalue(y1)=scal_objvalue(fun,foods(y1,:));
    end
    [bestvalue0,~]=min(objvalue);
    if bestvalue0<bestvalue%更新当前最优解
        bestvalue=bestvalue0;
    end
    trace(gen)=bestvalue;
    wucha(gen)=bestvalue-optimum;
end % End of ABC
end


function objvalue=scal_objvalue(fun,pop)
 objvalue=feval(fun,pop);%列向量
end

