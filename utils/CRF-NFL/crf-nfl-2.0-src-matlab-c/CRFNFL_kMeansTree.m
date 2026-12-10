%Copyright 2016-2024, Yanlin Duan, dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook; 
% CRFNFL_BPNN(Complete Random Forest base Noise Filtering Learing of BPNN)
% 建立100棵树 然后寻找最优去噪参数 
% 返回去噪后精度和相应的参数
function [best_precision,best_ntree,best_NI_threshold]=CRFNFL_kMeansTree(traindata,testdata)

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
precision=KMeansTree_ding(traindata,testdata);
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
        precision=KMeansTree_ding(traindata(isNoiseData==0,:),testdata); %调用系统分类算法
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

% by 丁鑫
function [precision]= KMeansTree_ding( data,test)%data为训练集，test为测试集，类别数默认为3，k为搜索的近邻点数
%result第一列为建树时间，第二列为搜索时间，第三列为精度
if ~isempty(find(data(:,1)==0, 1))  %如果标签是1和0，则改为1和-1
    data(data(:,1)==0)=-1;
    test(test(:,1)==0)=-1;
end
k=3;
% result=zeros(1,3);
s=size(test,1);%s为测试集的个数
co=0;%co为预测正确的测试数据个数
[~,d]=size(data);%d为维度
max=7*k;
%max=range*k;
% t1=clock;
T=Createk_meantree(data,'');%建树
% t2=clock;
% result(1)=etime(t2,t1);
% t1=clock;
queue(3*floor(log2(size(data,1)+1)+1))=struct('left','','mid','','right','','data',zeros(1,d+1));
for i=1:s
    a=0;b=0;
    node=T;
    num=0;%用于记录队列中数据个数
    count=0;%用于记录R中数据个数，最大为max
    R=zeros(max+1,d+1);%R用于存储查找到的count个近邻点，最后一列为到test(i)的距离
    %开始搜索
    while(1)
        while(1)
            if(isempty(node.left)||isempty(node.mid)||isempty(node.right))
                len=size(node.data,1);%len用于记录当前叶节点中的数据个数
                for j=1:len
                    R(count+j,1:d)=node.data(j,:);
                    R(count+j,d+1)=norm(node.data(j,2:d)-test(i,2:d));
                end
                count=count+len;
                break;
            else
                ld=norm(node.left.data(1,2:d)-test(i,2:d));
                md=norm(node.mid.data(1,2:d)-test(i,2:d));
                rd=norm(node.right.data(1,2:d)-test(i,2:d));%ld,md,rd分别为到测试点的距离
                [~,dmin]=min([ld,md,rd]);
                if(dmin==1)%从左分支继续搜索，同时把另外两个分支加入队列
                    if(isempty(node.mid.left)&&size(node.mid.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.mid.data(j,:),norm(node.mid.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.mid.left;
                        queue(num).mid=node.mid.mid;
                        queue(num).right=node.mid.right;
                        queue(num).data=[node.mid.data,md];
                    end
                    if(isempty(node.right.left)&&size(node.right.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.right.data(j,:),norm(node.right.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.right.left;
                        queue(num).mid=node.right.mid;
                        queue(num).right=node.right.right;
                        queue(num).data=[node.right.data,rd];
                    end
                    node=node.left;
                elseif(dmin==2)%从中分支继续搜索，同时把另外两个分支加入队列
                    if(isempty(node.left.left)&&size(node.left.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.left.data(j,:),norm(node.left.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.left.left;
                        queue(num).mid=node.left.mid;
                        queue(num).right=node.left.right;
                        queue(num).data=[node.left.data,ld];
                    end
                    if(isempty(node.right.left)&&size(node.right.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.right.data(j,:),norm(node.right.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.right.left;
                        queue(num).mid=node.right.mid;
                        queue(num).right=node.right.right;
                        queue(num).data=[node.right.data,rd];
                    end
                    node=node.mid;
                else          %从右分支继续搜索，同时把另外两个分支加入队列
                    if(isempty(node.left.left)&&size(node.left.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.left.data(j,:),norm(node.left.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.left.left;
                        queue(num).mid=node.left.mid;
                        queue(num).right=node.left.right;
                        queue(num).data=[node.left.data,ld];
                    end
                    if(isempty(node.mid.left)&&size(node.mid.data,1)==2)
                        for j=1:2
                            queue(num+j).left='';
                            queue(num+j).mid='';
                            queue(num+j).right='';
                            queue(num+j).data=[node.mid.data(j,:),norm(node.mid.data(j,2:d)-test(i,2:d))];
                        end
                        num=num+2;
                    else
                        num=num+1;
                        queue(num).left=node.mid.left;
                        queue(num).mid=node.mid.mid;
                        queue(num).right=node.mid.right;
                        queue(num).data=[node.mid.data,md];
                    end
                    node=node.right;
                end
            end
        end
        %再对queue进行降序排序，然后把最后一个赋给node，并出队列即num--
        if(~num||count>=max)%当已经找到max个近邻点或队列为空时停止遍历
            break;
        else
            MIN=queue(num).data(d+1);
            index=num;
            for j=1:num
                if(queue(j).data(d+1)<MIN)
                    index=j;
                    MIN=queue(j).data(d+1);
                end
            end
            que=queue(index);
            queue(index)=queue(num);
            queue(num)=que;
            node.data=queue(num).data(1:d);
            node.left=queue(num).left;
            node.mid=queue(num).mid;
            node.right=queue(num).right;
            num=num-1;
            clear que
        end
    end
    %搜索结束
    R=Sort1(R,d+1,1,count);%对找到的count个近邻点按距离升序排序
    for j=1:k
        if(R(j,1)==1)
            a=a+1;
        else
            b=b+1;
        end
    end
    if((a>b&&test(i,1)==1)||(a<b&&test(i,1)==-1))
        co=co+1;
    end
end
% toc
% t2=clock;
% result(2)=etime(t2,t1);
% result(3)=co/s;
precision=co/s;
end

function T=Createk_meantree(D,c)
%D为待聚类数据集，类别数为3
[n,d]=size(D);%n为数据集个数，d为维度
if(n>3)
    T.data=c;
    [id,c]=kmeans(D(:,2:d),3,'Start','sample','emptyaction','singleton');%('Start','newmethods')用k均值聚类算法把D分为3类，c存储3个中心点，id存储D中数据所属类别
    if(isnan(c(1,1))||isnan(c(2,1))||isnan(c(3,1)))
        data=centers2(D,3);
        T.left=Createk_meantree(data(1,:),'');
        T.mid=Createk_meantree(data(2,:),'');
        T.right=Createk_meantree(data(3,:),'');
    else
        data1=zeros(n,d);
        data2=zeros(n,d);
        data3=zeros(n,d);
        m1=0;m2=0;m3=0;
        for i=1:n
            if(id(i)==1)
                m1=m1+1;
                data1(m1,:)=D(i,:);
            elseif(id(i)==2)
                m2=m2+1;
                data2(m2,:)=D(i,:);
            else
                m3=m3+1;
                data3(m3,:)=D(i,:);
            end
        end
        c=[zeros(3,1),c];%中心点标签列统一为0
        T.left=Createk_meantree(data1(1:m1,:),c(1,:));
        T.mid=Createk_meantree(data2(1:m2,:),c(2,:));
        T.right=Createk_meantree(data3(1:m3,:),c(3,:));
    end
elseif(n==3)
    T.data=c;
    c=zeros(1,d);
    T.left=Createk_meantree(D(1,:),c);
    T.mid=Createk_meantree(D(2,:),c);
    T.right=Createk_meantree(D(3,:),c);
else
    T.data=D;
    T.left='';
    T.mid='';
    T.right='';
end
end
function result=Sort1(data,w,x,y)%按第w列升序排序
[~,s]=sort(data(x:y,w));
result=data;
for i=x:y
    result(i,:)=data(x+s(i-x+1)-1,:);
end
end