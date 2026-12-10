%Copyright 2016-2024, Yanlin Duan, dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook; 
% CRFNFL_BPNN(Complete Random Forest base Noise Filtering Learing of BPNN)
% 建立100棵树 然后寻找最优去噪参数 
% 返回去噪后精度和相应的参数
function [best_precision,best_ntree,best_NI_threshold]=CRFNFL_BPNN(traindata,testdata)

%计算isContin
isContiData=isContiFunc(traindata(:,2:end));

%添加序号
traindata=addOrdNum(traindata);

%建树100棵
simpRF=cell(1,100); %高效代码
for ntree=1:100
    simpRF{ntree}=CRT(traindata,isContiData,[]); %递归
end

traindata(:,end)=[]; %删除最后一列
numTrainSample=size(traindata,1);

%遍历树 高效代码
NLTCLabelS(numTrainSample,100)=0; %每列数据对应一棵树，每行对应一个数据样本，每个元素表示对应历史标签序列最后两次变化之间的个数
for nTree=1:100 
    subresult=checkTreeLeaf(simpRF{nTree});
    subresult=sortrows(subresult,1); %按照最初 traindata sample 的顺序排列
    NLTCLabelS(:,nTree)=subresult(:,2); %高效代码
end


%开始寻优 更新返回值
result(101,3)=0; %[precision ntree ni_threshold]
%添加原始精度
precision=BPnetwordf(traindata,testdata);
result(1,:)=[precision,0,0];
for ntree=10:10:100
    for NI_threshold=2:1:11
        subNLTCLabelS=NLTCLabelS(:,1:ntree);
        subNLTCLabelS(subNLTCLabelS<NI_threshold)=0; %不是噪声
        subNLTCLabelS(subNLTCLabelS>=NI_threshold)=1; % 是噪声
        isNoiseData=zeros(1,numTrainSample);  %1 是噪声 0 不是噪声
        for i=1:numTrainSample
            if sum(subNLTCLabelS(i,:))>0.5*ntree %投票决策
                isNoiseData(i)=1;  %是噪声
            end
        end
        %测精度
        precision=BPnetwordf(traindata(isNoiseData==0,:),testdata); %调用系统分类算法
        result(ntree+NI_threshold-10,:)=[precision,ntree,NI_threshold];
    end
end

% 找最大的精度对应的参数
[~,maxIndex]=max(result(:,1));
best_precision=result(maxIndex,1);
best_ntree=result(maxIndex,2);
best_NI_threshold=result(maxIndex,3);
end


%生成简单随机决策树
%2017-3-2
%随机选取最优划分
%输入 data:第一列为标签  
%          最后一列为序号
%     isContinuData 一行n-2列
%                   标记data的普通属性是否为连续型属性,在划分数据时会用到     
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
tree=struct();

%检查是否是叶子节点
% 叶子节点的 value 包含数据和标签
% 非叶子节点 value 只包含标签
%叶子条件一：length==1
if m<2
    value=struct();
    value.datas=data(1,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end 
%叶子条件二：标签属性相同
if length(unique(data(:,1)))==1
    value=struct();
    value.datas=data(:,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end
%叶子条件三：属性全部相同，标签不同
%这种情况属于下面的数据异常处理部分
%处理办法：如果是两个数据，则定义为下一层树的左右孩子
%          如果是三个数据，则定义为下两层的树的孩子

%对非叶子节点进行数据划分
%随机产生划分属性以及该属性中的值

nNum=n-2;
randArry=randperm(nNum);
flagtemp=0;
for i=1:nNum
    bestAttribute=randArry(i);
    if length(unique(data(:,bestAttribute+1)))>1
        flagtemp=1;
        break
    end        
end
%出现数据方面的异常
%处理的方法就是当成叶子节点的条件之一处理
if flagtemp==0
    %所有的属性上面的值都是相同的，但是标签列不同
    %error('所有的属性上面的值都是相同的,但是标签列不同.');
    disp('数据异常 ...');
    len=length(data(:,1));
    if len>5
        data(1:3,1:5)
    else
        data(:,1:5)
    end
    labe=unique(data(:,1));
    labeLen=length(labe);
    
    if labeLen==2  %二分类
        value=struct();
        value.datas=data(:,n);
        value.labels=[data(1,1),upLabels]; %任意值 没有实际作用
        tree.value=value;
        
        leftvalue=struct();
        leftvalue.datas=data(data(:,1)==labe(1),n);
        leftvalue.labels=[labe(1),upLabels]; %左子树为一个
        rightvalue=struct();
        rightvalue.datas=data(data(:,1)==labe(2),n);
        rightvalue.labels=[labe(2),upLabels]; %右子树为一个
        
        leftleaf=struct();
        leftleaf.value=leftvalue;
        rightleaf=struct();
        rightleaf.value=rightvalue;
        tree.leftLeaf=leftleaf;
        tree.rightLeaf=rightleaf;
    elseif labeLen>2  %多分类以根节点形式结束建树过程
        disp('多分类 ...');
%         labe
        value=struct();
        value.datas=data(:,n);
        value.labels=[mode(data(:,1)),upLabels];
        tree.value=value;
        
    end
    return
end
tempArry=unique(data(:,bestAttribute+1));
bestValueNum=randperm(length(tempArry));
if isContinuData(bestAttribute)==1  %是连续型
    bestValue=(tempArry(bestValueNum(1))+tempArry(bestValueNum(2)))/2;
    %划分数据
    leftData=data(data(:,bestAttribute+1)<=bestValue,:);
    rightData=data(data(:,bestAttribute+1)>bestValue,:);
elseif isContinuData(bestAttribute)==0 %离散属性
    bestValue=tempArry(bestValueNum(1));
    %划分数据
    leftData=data(data(:,bestAttribute+1)==bestValue,:);
    rightData=data(data(:,bestAttribute+1)~=bestValue,:);
end

labels=[mode(data(:,1)),upLabels];
value=struct();
value.datas=data(:,n);
value.labels=labels;
tree.value=value;
tree.leftLeaf=CRT(leftData,isContinuData,labels);
tree.rightLeaf=CRT(rightData,isContinuData,labels);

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
isContiData=zeros(1,n);
for i=1:n
    %如果不同值是总个数的三分之一以上表示是连续属性
    if length(unique(data(:,i)))>m 
        isContiData(i)=1;
    end
end
end

function [pre]=BPnetwordf(traindata,testdata)
trainlabel=traindata(:,1)';
traindata=traindata(:,2:end)';
testlabel=testdata(:,1)';
testdata=testdata(:,2:end)';
mlabel=minmax(unique(trainlabel'));

% 归一化处理 traindata testdata 
mtrain=minmax(traindata);
mtrain=minmax(mtrain');
if mtrain(1,1)<-1 || mtrain(2,2)>1
    disp('归一化 ...');
    [traindata,~]=mapminmax(traindata);
    [testdata,~]=mapminmax(testdata);
end

%建立网络
net=newff(traindata,trainlabel,3,{},'trainscg'); % traingdm 
%训练网络
net.trainParam.epochs=150;
net.trainParam.goal=0.01;
net.trainParam.lr=0.01;
net=train(net,traindata,trainlabel);

%得到结果
prelabel=sim(net,testdata);

tmlabel=mean(mlabel);
for i=1:length(prelabel)
    if prelabel(i)>=tmlabel
        prelabel(i)=mlabel(2);
    else
        prelabel(i)=mlabel(1);
    end
end
pre=length(find(prelabel==testlabel))/length(testlabel);
end