%Copyright 2016-2024, Yanlin Duan, dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook; 
%CRFNFL(Complete Random Forest base Noise Filtering Learing)
%输入训练数据集traindata;森林规模ntree;噪声强度ni-threshold 
%输出去噪后的训练集deNoiseData
function [ deNoiseData ]=CRFNFL(traindata,ntree,NI_threshold) %NI-threshold

%计算isContin
isContiData=isContiFunc(traindata(:,2:end));

%添加序号
traindata=addOrdNum(traindata);

%建森林
simpRF=cell(1,ntree); %高效代码
for ntree=1:ntree
    simpRF{ntree}=CRT(traindata,isContiData,[]); 
end

traindata(:,end)=[]; %删除最后一列
numTrainSample=size(traindata,1);

%遍历树 高效代码
NLTCLabelS(numTrainSample,ntree)=0; %每列数据对应一棵树，每行对应一个数据样本，每个元素表示对应历史标签序列最后两次变化之间的个数
for nTree=1:ntree
    subresult=checkTreeLeaf(simpRF{nTree});
    subresult=sortrows(subresult,1); %按照最初 traindata sample 的顺序排列
    NLTCLabelS(:,nTree)=subresult(:,2); %高效代码
end

%检测噪声
NLTCLabelS(NLTCLabelS<NI_threshold)=0; %不是噪声
NLTCLabelS(NLTCLabelS>=NI_threshold)=1; % 是噪声

%数据样本序号
isNoiseData(1:numTrainSample)=0;  %1 是噪声 0 不是噪声
for i=1:numTrainSample
    if sum(NLTCLabelS(i,:))>0.5*ntree %投票决策
        isNoiseData(i)=1;  %是噪声
    end
end
deNoiseData=traindata(isNoiseData==0,:); %去噪之后的训练数据集

end

%检查一棵树的情况 返回检查所有叶子节点的标签序列的情况
%输入：一棵检测噪声的随机树
%输出：树中包含的所有叶子（数据）的标签序列的检查结果
%      [datas,num]  datas 表示数据样本序列 
%                   num 表示the num of last two change between labelSequence
function [result]=checkTreeLeaf(srTree)
if length(fieldnames(srTree))>2  
    resultL=checkTreeLeaf(srTree.leftLeaf);
    resultR=checkTreeLeaf(srTree.rightLeaf);
    result=[resultL;resultR];
else
    datas=srTree.value.datas;
    subresult=checkLabelSequence(srTree.value.labels);
    result=zeros(length(datas),2);
    result(:,1)=datas;
    result(:,2)=subresult;
end
end

%检查一条历史节点标签序列labelSequence
%输入:一串数字表示历史节点的labelSequence
%输出:最后两次变化之间的个数
function [result]=checkLabelSequence(labels)
nlen=length(labels);
ch1=0;
for i=1:nlen-1
    if labels(i)~=labels(i+1)
        ch1=i; %第一次变化位置
        break
    end
end
if ch1==0 %序列标签相同
    result=0;
    return
end
ch2=0;
for i=ch1+1:nlen-1
    if labels(i)~=labels(i+1)
        ch2=i;
        break
    end
end
if ch2==0 %只有一次变化
    ch2=nlen;
end
result=ch2-ch1;
end

%添加序号
function [reData]=addOrdNum(data)
[m,~]=size(data);
m=1:m;
m=m';
reData=[data,m];
end

%是否是连续型属性,data为纯普通属性
%isContiData: 1表示连续型属性　0表示离散属性
function [isContiData]=isContiFunc(data)
[m,n]=size(data);
m=m/3;
% isContiData=zeros(1,n);
isContiData(1,n)=0; % 高效
for i=1:n
    %如果不同值是总个数的三分之一以上表示是连续属性
    if length(unique(data(:,i)))>m 
        isContiData(i)=1;
    end
end
end

%生成简单随机决策树
%2017-3-2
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
