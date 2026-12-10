%Generate a completely random (binary) tree
%Copyright 2016-2024, Yanlin Duan,dyling2016@163.com; Shuyin Xia,xia_shuyin@outlook
%@2017-3-2
%Randomly select the optimal division
%Input data:The first column is the label 
%          The last column is the serial number
%     isContinuData 1 line n-2 column
%                 Whether the normal attribute of the tag data is a continuous attribute is used when dividing the data
%                 for example£º[1 1 0 1 0]  where:1 indicates that the column data is continuous data such as age, 0 indicates that the column data is discrete data such as gender
%     upLabels  save the Labels sequences of perants node

%Output a binary tree: 
%           Non-leaf nodes£ºThere is no need to save the current partitioning method (since it is no longer used to divide the data)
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
