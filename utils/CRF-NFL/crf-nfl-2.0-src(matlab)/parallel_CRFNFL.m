%Copyright 2016-2024, Yanlin Duan, dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook; 
% parallel_CRFNFL(Complete Random Forest base Noise Filtering Learing of parallel design ) 
% Build 100 trees and then find the optimal de-noising parameters
% Returns the de-noising accuracy and the corresponding parameters
% method : 1 = knn; 2 = SVM; 3 = BPNN;
%          4 = Cart;5 = k means tree ;6 = logical regression
function [best_precision,best_ntree,best_NI_threshold,result]=parallel_CRFNFL(traindata,testdata,method)

k=3; %knn 

%Whether each feature data is a continuous attribute
isContiData=isContiFunc(traindata(:,2:end));

%Add sequence number to each data sample
traindata=addOrdNum(traindata);

%Generate a forest
simpRF=cell(1,100); 
for ntree=1:100
    simpRF{ntree}=CRT(traindata,isContiData,[]); 
end

traindata(:,end)=[]; %Delete the last row
numTrainSample=size(traindata,1);

%Visit each binary tree in the forest
NLTCLabelS(numTrainSample,100)=0; %Each column corresponds to a tree, each row corresponds 
                                    %to a data sample, each element represents the number 
                                    %of changes between the last two changes in the history 
                                    %label sequence
for nTree=1:100 
    subresult=checkTreeLeaf(simpRF{nTree});
    subresult=sortrows(subresult,1); %In the order of the original traindata sample
    NLTCLabelS(:,nTree)=subresult(:,2); 
end

%Start the search update return value
result(101,3)=0; %[precision ntree ni_threshold]
%Add original precision
if method==1
    precision=KNNeighbor(traindata,testdata,k);
elseif method==2
    precision=SVMachinef(traindata,testdata);
elseif method==3
    precision=BPnetwordf(traindata,testdata);
elseif method==4
    precision=DecisionTreeF(traindata,testdata);
elseif method==5
    precision=KMeansTree_ding(traindata,testdata);
elseif method==6
    precision=GlmFitF(traindata,testdata);
else
    disp('Input the value of method between 1 and 6.')
    return
end
result(1,:)=[precision,0,0];
for ntree=10:10:100
    for NI_threshold=2:1:11
        subNLTCLabelS=NLTCLabelS(:,1:ntree);
        subNLTCLabelS(subNLTCLabelS<NI_threshold)=0; %Is not the noise data
        subNLTCLabelS(subNLTCLabelS>=NI_threshold)=1; % Is the noise data
        isNoiseData=zeros(1,numTrainSample);  %1:is the noise 0 :is not the noise data(default is 0)
        for i=1:numTrainSample
            if sum(subNLTCLabelS(i,:))>0.5*ntree %Voting
                isNoiseData(i)=1;  %
            end
        end
        %Save the test precision 
        %Call the system classification basic algorithm
        if method==1
            precision=KNNeighbor(traindata(isNoiseData==0,:),testdata,k);
        elseif method==2
            precision=SVMachinef(traindata(isNoiseData==0,:),testdata);
        elseif method==3
            precision=BPnetwordf(traindata(isNoiseData==0,:),testdata);
        elseif method==4
            precision=DecisionTreeF(traindata(isNoiseData==0,:),testdata);
        elseif method==5
            precision=KMeansTree_ding(traindata(isNoiseData==0,:),testdata);
        elseif method==6
            precision=GlmFitF(traindata(isNoiseData==0,:),testdata);
        end
        result(ntree+NI_threshold-10,:)=[precision,ntree,NI_threshold];
    end
end

% Find the maximum precision corresponding to the parameters
[~,maxIndex]=max(result(:,1));
best_precision=result(maxIndex,1);
best_ntree=result(maxIndex,2);
best_NI_threshold=result(maxIndex,3);
end

%Generate a completely random decision tree
%Copyright 2016-2024, Yanlin Duan,dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook
%@2017-3-2
%Randomly select the optimal division
%Input data:The first column is the label 
%          The last column is the serial number
%     isContinuData 1 line n-2 column
%                 Whether the normal attribute of the tag data is a continuous attribute is used when dividing the data
%                 for example：[1 1 0 1 0]  where:1 indicates that the column data is continuous data such as age, 0 indicates that the column data is discrete data such as gender
%     upLabels  save the Labels sequences of perants node

%Output a binary tree: 
%           Non-leaf nodes：There is no need to save the current partitioning method (since it is no longer used to divide the data)
%                       Only save the current and previous data of the most categories of records (the current category on the front of the matrix)
%                       value:labels
%           leaf nodes(A single sample or a collection of the same category):Save the current data sequence number
%                                            Current and previous record of the most categories
%                                            (The current category is placed at the top of the matrix)
%                                            value:[datas,labels]
function [tree]=CRT(data,isContinuData,upLabels)

if isempty(data)
    error('The data is empty ...');
end

[m,n]=size(data);

% Check if it is a leaf node
% The value of the leaf node contains data and labels
% Non-leaf node value contains only tags
% Leaf condition one: length == 1
if m<2
    tree=struct('value','');
    value=struct('datas','','labels','');
    value.datas=data(1,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end 
% Leaf condition two: label attribute is same
if length(unique(data(:,1)))==1
    tree=struct('value','');
    value=struct('datas','','labels','');
    value.datas=data(:,n);
    value.labels=[data(1,1),upLabels];
    tree.value=value;
    return
end
% Of the leaves condition three: all the same attributes, different labels
% This situation belongs to the following data exception handling section
% Approach: If it is two types of data, then defined as the next two layers of the tree's children
% Is defined as a leaf node if it is a multi-class data

% Data for non-leaf nodes
% Randomly generates the partition attribute and the value in the attribute
nNum=n-2;
randArry=randperm(nNum);
flagtemp=0;
for i=1:nNum
    bestAttribute=randArry(i);
    if length(unique(data(:,bestAttribute+1)))>1
        flagtemp=1; % Found a division column
        break
    end        
end

% There are data anomalies
%The method of processing is treated as one of the conditions of the leaf node
if flagtemp==0
    %The values above are the same for all attributes, but the label columns are different
    %error('The values above are the same for all attributes, but the label columns are different.');
    disp('There are data anomalies ...');
    if length(data(:,1))>5
        data(1:3,1:5)
    else
        data(:,1:5)
    end
    labe=unique(data(:,1));
    
    if length(labe)==2  %Two categories
        tree=struct('value','','leftLeaf','','rightLeaf','');
        value=struct('datas','','labels','');
        value.datas=data(:,n);
        value.labels=upLabels; %Any value has no real effect
        tree.value=value;
        
        leftvalue=struct('datas','','labels','');
        leftvalue.datas=data(data(:,1)==labe(1),n);
        leftvalue.labels=[labe(1),upLabels]; %Left subtree is one
        rightvalue=struct('datas','','labels','');
        rightvalue.datas=data(data(:,1)==labe(2),n);
        rightvalue.labels=[labe(2),upLabels]; %The right sub tree is one
        
        leftleaf=struct('value','');
        leftleaf.value=leftvalue;
        rightleaf=struct('value','');
        rightleaf.value=rightvalue;
        tree.leftLeaf=leftleaf;
        tree.rightLeaf=rightleaf;
    else  %Multi-classification in the form of a root node to complete the process
        disp('Multi-classification...');
%         labe
        tree=struct('value','');
        value=struct('datas','','labels','');
        value.datas=data(:,n);
        value.labels=[mode(data(:,1)),upLabels];
        tree.value=value;
    end
    return
end

%The non-leaf nodes divide the data as follows
randArry=unique(data(:,bestAttribute+1));
bestValueNum=randperm(length(randArry));
if isContinuData(bestAttribute)==1  %Is continuous type
    bestValue=(randArry(bestValueNum(1))+randArry(bestValueNum(2)))/2;
    %Divide the data
    leftData=data(data(:,bestAttribute+1)<=bestValue,:);
    rightData=data(data(:,bestAttribute+1)>bestValue,:);
elseif isContinuData(bestAttribute)==0 %Discrete attributes
    bestValue=randArry(bestValueNum(1));
    %Divide the data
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

%Check the situation of a tree to check the sequence of all the leaf nodes
%Input: A random tree that detects noise
%Output: The check result of the tag sequence of all the leaves (data) contained in the tree
%      [datas,num]  datas:Indicates the data number
%                   num: The number of last two change between labelSequence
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


%Check a sequence of historical node tags 
%Input: A string of numbers representing the labelSequence of the history node
%Output: the number of changes between the last two
function [result]=checkLabelSequence(labels)
nlen=length(labels);
ch1=0;
for i=1:nlen-1
    if labels(i)~=labels(i+1)
        ch1=i; %The first change position
        break
    end
end
if ch1==0 %Sequence tag is the same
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
if ch2==0 %Only has one change
    ch2=nlen;
end
result=ch2-ch1;
end


%Add the serial number
function [reData]=addOrdNum(data)
[m,~]=size(data);
m=1:m;
m=m';
reData=[data,m];
end

%Input: Whether it is a continuous attribute, data does not contain label attributes
%Output:isContiData: 1 represents a continuous attribute;0 represents discrete attributes
function [isContiData]=isContiFunc(data)
[m,n]=size(data);
m=m/3;
% isContiData=zeros(1,n);
isContiData(1,n)=0; 
for i=1:n
    %If the different values are more than one 
    %third of the total number of representations are consecutive attributes
    if length(unique(data(:,i)))>m 
        isContiData(i)=1;
    end
end
end

%System classification algorithm package
function [pre]=SVMachinef(traindata,testdata)
trainlabel=traindata(:,1);
traindata=traindata(:,2:end);
testlabel=testdata(:,1);
testdata=testdata(:,2:end);
% svm_struct=svmtrain(traindata,trainlabel,'Kernel_Function','quadratic','Method','LS');       % quadratic  LS
% prelabel=svmclassify(svm_struct,testdata);
svm_struct=fitcsvm(traindata,trainlabel,'KernelFunction','polynomial');       % rbf
prelabel=predict(svm_struct,testdata);

pre=length(find(prelabel==testlabel))/length(testlabel);
end

function [pre]=KNNeighbor(traindata,testdata,k)
testdatalabel=testdata(:,1);
prelabel=knnclassify(testdata(:,2:end),traindata(:,2:end),traindata(:,1),k);
pre=length(find(prelabel==testdatalabel))/length(testdatalabel);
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

%Build net
net=newff(traindata,trainlabel,3,{},'trainscg'); % traingdm 
%train
net.trainParam.epochs=150;
net.trainParam.goal=0.01;
net.trainParam.lr=0.01;
net=train(net,traindata,trainlabel);

%gain the result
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

function [pre]=DecisionTreeF(traindata,testdata)
tree=fitctree(traindata(:,2:end),traindata(:,1));%cart tree
prelabel=predict(tree,testdata(:,2:end));
pre=length(find(prelabel==testdata(:,1)))/size(testdata,1);
end

function [precision]=GlmFitF(traindata,testdata)
trainlabel=traindata(:,1);
traindata=traindata(:,2:end);
testlabel=testdata(:,1);
testdata=testdata(:,2:end);
if ~isempty(find(trainlabel==-1,1))
    trainlabel(trainlabel==-1)=0;
    testlabel(testlabel==-1)=0;
end

a=glmfit(traindata,trainlabel,'binomial','link','logit');
prelabel=glmval(a,testdata,'logit');

prelabel(prelabel>0.5)=1;
prelabel(prelabel<=0.5)=0;

precision=length(find(prelabel==testlabel))/length(testlabel);

end

% by XinDing
function [precision]= KMeansTree_ding( data,test)
%data:training data sample sets，test:test data sample sets，the number of class is 3，
%k:Search for the nearest neighbor
%result:  The first column for the creation of time, 
        % the second column for the search time,
        % the third column for the accuracy
if ~isempty(find(data(:,1)==0, 1))  %If the labels are 1 and 0, they are changed into 1 and -1
    data(data(:,1)==0)=-1;
    test(test(:,1)==0)=-1;
end
k=3;
% result=zeros(1,3);
s=size(test,1);%s:the number of test data sets
co=0;%coTo predict the correct number of test data
[~,d]=size(data);%d:the number of attributes
max=7*k;
%max=range*k;
% t1=clock;
T=Createk_meantree(data,'');%generating tree
% t2=clock;
% result(1)=etime(t2,t1);
% t1=clock;
queue(3*floor(log2(size(data,1)+1)+1))=struct('left','','mid','','right','','data',zeros(1,d+1));
for i=1:s
    a=0;b=0;
    node=T;
    num=0;%save the number of data samples in the queue
    count=0;% It is used to record the number of data in R, max is upper limit
    R=zeros(max+1,d+1);%R is used to store the count of nearest neighbor 
    %points, and the last column is the distance to test (i)
    %start search
    while(1)
        while(1)
            if(isempty(node.left)||isempty(node.mid)||isempty(node.right))
                len=size(node.data,1);%len:used to record the number of data in the current leaf node
                for j=1:len
                    R(count+j,1:d)=node.data(j,:);
                    R(count+j,d+1)=norm(node.data(j,2:d)-test(i,2:d));
                end
                count=count+len;
                break;
            else
                ld=norm(node.left.data(1,2:d)-test(i,2:d));
                md=norm(node.mid.data(1,2:d)-test(i,2:d));
                rd=norm(node.right.data(1,2:d)-test(i,2:d));
                %ld,md,rd:the distence from here to the test point
                [~,dmin]=min([ld,md,rd]);
                if(dmin==1)
                    %Continue searching from the left branch while adding the other two branches to the queue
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
                elseif(dmin==2)
                    %From the branch to continue to search, while the 
                    %other two branches to join the queue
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
                else
                    %Continue search from the right branch, while adding the other two branches to the queue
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
        %And then sort the queue in descending order, and then 
        %assigned to the last node node, and out of the queue that num -
        if(~num||count>=max)%Stop traversing when max neighbor points or queues have been found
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
    %end the search
    R=Sort1(R,d+1,1,count);
    %Find the count of neighbors by sorting by distance in ascending order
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
%D is the cluster to be clustered, and the number of classes is 3
[n,d]=size(D);%n:the number of data sample，d:the number of attributes
if(n>3)
    T.data=c;
    [id,c]=kmeans(D(:,2:d),3,'Start','sample','emptyaction','singleton');
    %('Start','newmethods')With k mean clustering algorithm to D is divided into three 
    %categories, c storage of three central points, id storage D data in the category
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
        c=[zeros(3,1),c];%The coordinate of center default [0,0,0]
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
function result=Sort1(data,w,x,y)%Sorted the w row data in ascending order
[~,s]=sort(data(x:y,w));
result=data;
for i=x:y
    result(i,:)=data(x+s(i-x+1)-1,:);
end
end
