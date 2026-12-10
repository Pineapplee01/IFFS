%生成完全随机决策树
%Copyright 2016-2024, Yanlin Duan,dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook
%@2017-3-2
%随机选取最优划分
%输入 data:第一列为标签  
%          最后一列为序号
%     isContinuData 一行n-2列
%                 标记data的普通属性是否为连续型属性,在划分数据时会用到，
%                 例如：[1 1 0 1 0]  其中：1表示该列数据为诸如age的连续型数据 ,0 表示该列数据为诸如gender的离散型数据
%     upLabels  保存了父节点的Labels值

%输出 tree: 二叉树
%           非叶子节点：不需要保存当前划分方法(因为不再用来划分数据)
%                       仅仅保存当前以及之前数据的最多类别记录(当前类别放在矩阵的最前面)
%                       value:labels
%           叶子(单个样本或者同类别样本集合):保存当前数据序列号
%                                            当前以及之前的最多类别记录
%                                            (当前类别放在矩阵的最前面)
%                                            value:[datas,labels]
function [tree]=CRT(data,isContinuData,upLabels)

if isempty(data)
    error('The data is empty ...');
end

[m,n]=size(data);

%检查是否是叶子节点
% 叶子节点的 value 包含数据和标签
% 非叶子节点 value 只包含标签
%叶子条件一：length==1
if m<2
    tree=struct('value','');
    value=struct('datas','','labels','');
    value.datas=data(1,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end 
%叶子条件二：标签属性相同
if length(unique(data(:,1)))==1
    tree=struct('value','');
    value=struct('datas','','labels','');
    value.datas=data(:,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end
%叶子条件三：属性全部相同，标签不同
%这种情况属于下面的数据异常处理部分
%处理办法：如果是两类数据，则定义为下两层的树的孩子
%          如果是多类数据，则定义为叶子节点

%对非叶子节点进行数据划分
%随机产生划分属性以及该属性中的值

nNum=n-2;
randArry=randperm(nNum);
flagtemp=0;
for i=1:nNum
    bestAttribute=randArry(i);
    if length(unique(data(:,bestAttribute+1)))>1
        flagtemp=1; %找到了划分列
        break
    end        
end

%出现数据方面的异常
%处理的方法就是当成叶子节点的条件之一处理
if flagtemp==0
    %所有的属性上面的值都是相同的，但是标签列不同
    %error('所有的属性上面的值都是相同的,但是标签列不同.');
    disp('数据异常 ...');
    if length(data(:,1))>5
        data(1:3,1:5)
    else
        data(:,1:5)
    end
    labe=unique(data(:,1));
    
    if length(labe)==2  %二分类
        tree=struct('value','','leftLeaf','','rightLeaf','');
        value=struct('datas','','labels','');
        value.datas=data(:,n);
        value.labels=upLabels; %任意值 没有实际作用
        tree.value=value;
        
        leftvalue=struct('datas','','labels','');
        leftvalue.datas=data(data(:,1)==labe(1),n);
        leftvalue.labels=[labe(1),upLabels]; %左子树为一个
        rightvalue=struct('datas','','labels','');
        rightvalue.datas=data(data(:,1)==labe(2),n);
        rightvalue.labels=[labe(2),upLabels]; %右子树为一个
        
        leftleaf=struct('value','');
        leftleaf.value=leftvalue;
        rightleaf=struct('value','');
        rightleaf.value=rightvalue;
        tree.leftLeaf=leftleaf;
        tree.rightLeaf=rightleaf;
    else  %多分类以根节点形式结束建树过程
        disp('多分类 ...');
%         labe
        tree=struct('value','');
        value=struct('datas','','labels','');
        value.datas=data(:,n);
        value.labels=[mode(data(:,1)),upLabels];
        tree.value=value;
    end
    return
end

%非叶子节点按照下面的方式划分数据
randArry=unique(data(:,bestAttribute+1));
bestValueNum=randperm(length(randArry));
if isContinuData(bestAttribute)==1  %是连续型
    bestValue=(randArry(bestValueNum(1))+randArry(bestValueNum(2)))/2;
    %划分数据
    leftData=data(data(:,bestAttribute+1)<=bestValue,:);
    rightData=data(data(:,bestAttribute+1)>bestValue,:);
elseif isContinuData(bestAttribute)==0 %离散属性
    bestValue=randArry(bestValueNum(1));
    %划分数据
    leftData=data(data(:,bestAttribute+1)==bestValue,:);
    rightData=data(data(:,bestAttribute+1)~=bestValue,:);
end

tree=struct('value','','leftLeaf','','rightLeaf','');
value=struct('datas','','labels','');
value.datas=data(:,n);
value.labels=[mode(data(:,1)),upLabels];
tree.value=value;
tree.leftLeaf=CRT(leftData,isContinuData,[mode(data(:,1)),upLabels]);
tree.rightLeaf=CRT(rightData,isContinuData,[mode(data(:,1)),upLabels]);

end
