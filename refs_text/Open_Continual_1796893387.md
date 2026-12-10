<!-- Page 1 -->

IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024 8967

# Open Continual Feature Selection via Granular-Ball

# Knowledge Transfer

Xuemei Cao , Xin Yang , Member, IEEE, Shuyin Xia , Member, IEEE, Guoyin Wang , Senior Member, IEEE, and Tianrui Li , Senior Member, IEEE

Abstract—This paper presents a novel framework for continual feature selection (CFS) in data preprocessing, particularly in the context of an open and dynamic environment where unknown classes may emerge. CFS encounters two primary challenges: the discovery of unknown knowledge and the transfer of known knowl edge. To this end, we propose a GBCFS method, which combines the strengths of continual learning (CL) with granular-ball computing (GBC). The GBCFS method focuses on constructing a granular ball knowledge base to detect unknown classes and facilitate the transfer of previously learned knowledge for further feature se lection. GBCFS consists of two stages: initial learning and open learning. The former aims to establish an initial knowledge base through multi-granularity representation using granular balls. The latter utilizes prior granular-ball knowledge to identify unknowns, updates the knowledge base for granular-ball knowledge transfer, reinforces old knowledge, and integrates new knowledge. Sub sequently, we devise an optimal feature subset mechanism that incorporates minimal new features into the existing optimal subset, often yielding superior results during each period. Extensive ex perimental results on public benchmark datasets demonstrate our method’s superiority in terms of both effectiveness and efficiency compared to state-of-the-art feature selection methods.

Index Terms—Rough set, granular-ball computing, feature selection, continual learning, knowledge transfer, open set.

I. INTRODUCTION

WITH the rapid advancement of data acquisition and storage technologies, the datasets generated in prac tical applications are often large-scale and high-dimensional. Ubiquitously, these datasets encompass redundant or irrelevant features, which not only exacerbate the challenges inherent in learning task modeling, but also may lead to poor learning per formance and model interpretability. Therefore, how to reduce the dimensionality of such datasets to improve the performance

Manuscript received 8 March 2024; revised 7 June 2024; accepted 1 July 2024. Date of publication 16 July 2024; date of current version 13 November 2024. This work was supported in part by the Natural Science Foundation of Sichuan Province under Grant 2022NSFSC0528 and in part by the Sichuan Science and Technology Program under Grant 2024YFHZ0024. Recommended for acceptance by L. Nie. (Corresponding author: Xin Yang.) Xuemei Cao and Xin Yang are with the School of Computing and Artificial Intelligence, Southwestern University of Finance and Economics, Chengdu 611130, China (e-mail: caoxuemei.qpz@gmail.com; yangxin@swufe.edu.cn). Shuyin Xia and Guoyin Wang are with the Chongqing Key Labora tory of Computational Intelligence, Chongqing University of Posts and Telecommunications, Chongqing 400065, China (e-mail: xiasy@cqupt.edu.cn; wanggy@cqupt.edu.cn). Tianrui Li is with the School of Computing and Artificial Intelligence, South west Jiaotong University, Chengdu 611756, China (e-mail: trli@swjtu.edu.cn). Digital Object Identifier 10.1109/TKDE.2024.3428485 of subsequent tasks has become an urgent problem to be solved immediately in various practical applications. Feature selection, or attribute reduction, is an effective tech nique to mitigate the above problem. Its essence lies in finding an ‘optimal feature subspace’ by removing unimportant features from the original feature space without degrading the perfor mance of the learning model and at the same time achieving the purpose of dimensionality reduction. At present, feature selection has attracted significant interest in academia and has been widely utilized in clustering analysis, classification learn ing, approximate reasoning, and data mining \[1\]. Over the past three decades, a variety of feature selection methods have been developed, and their research focus has changed as technology has advanced \[2\], \[3\]. Earlier studies primarily sought to identify a more precise feature subspace for specific tasks. In recent years, there has been a growing interest in the dynamic nature of real-world data, with attempts to address the challenges posed by the continuous growth of samples, the continuous addition of features, and the constant change in feature values. However, the success of all these methods depends on the assumption that all class labels are known and presented to the learner before feature selection takes place. This implies that neither of these methods encountered any unseen classes during either the training or testing phases. This assumption provides a simplified abstraction that enables complex tasks to be addressed in a more tractable manner, leading to the flourishing development of feature selection techniques. It bears emphasizing that the real world represents an open environment subject to constant change. Compared to the static data of the closed environment in the past, the open environment will not only increases known instances but also instances of unknown classes. Accordingly, the assumptions of traditional methods are invalid in many practical scenarios where not all class labels can be present in advance. For example, consider the scenario of forest disease monitoring aided by a ma chine learning model whose performance is enhanced by feature selection on signals sent from numerous sensors deployed in the forest \[4\]. Since environmental changes can cause new forest diseases to emerge, such as those caused by a new invasive pest, it is infeasible for humans to enumerate all possible disease class labels at the beginning of modeling. An interesting question is, if we use high-level computers to generate these classes in advance, should we develop new meth ods to make reasonable assumptions about the feature values of the new classes and compute them, or should we wait a long time

1041-4347 © 2024 IEEE. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 2 -->

8968 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

until all the classes are known and then implement the learning process? Unfortunately, even if users have knowledge about it, it is impossible to predict which classes will emerge in the future and when they will manifest. At the same time, retaining all past data for an indefinite duration becomes prohibitively costly and infeasible when new classes emerge at a substantially delayed point in time. Obviously, these solutions will lead to high storage costs and expensive computation times and are thus not suitable for practical applications. Furthermore, when open data arrives in the form of streams, existing feature selection methods must learn all the data from scratch and fail to leverage previously learned knowledge, incurring redundant computational costs and slowing response to new data. It is worth noting that for privacy protection reasons, historical data may not be accessible once hidden, making it impossible to combine old and new data to obtain comprehensive training data. Ideally, a more pragmatic way would be to transfer previously learned knowledge to new periods, guiding rapid learning in new data. The focus should be on improving or updating the trained feature selection model based solely on new data, avoiding starting from scratch. Regrettably, model updates with new data can lead to the well-known issue of losing previously acquired knowledge, known as catastrophic forgetting. To mitigate this, a new learning paradigm, Continual Learning (CL), has been recently proposed \[5\], \[6\]. CL aims to facilitate knowledge transfer and prevent knowledge forgetting across a sequence of tasks. However, most current CL studies focus on predictive tasks in neural networks and lack methodologies for feature selection. Compared to the representation of knowledge via network parameters in CL, the depiction of knowledge in feature selection is observed to be more challenging. To address this complexity, the introduction and development of innovative theories and mechanisms are required. Granular-ball computing (GBC) is a new sample space repre sentation method that is efficient, robust, and has good knowl edge representation capabilities. It has garnered increasing at tention from researchers and has been successfully applied in classification \[7\], clustering \[8\], and feature selection \[9\]. Although a recent innovation, GBC’s concept is rooted in the large-scale priority characteristics and multi-granularity cog nitive mechanisms of humans, first discovered in 1982. The primary objective of GBC is the construction of an optimal set of granular balls, focusing on coverage, purity, and quantity. Yet, its application in scenarios involving unknown class addition in open environments has not been studied, making it a worthwhile topic for investigation. Based on the aforementioned observations, CL is introduced into feature selection to avoid redundant computations through knowledge transfer. A novel framework for continual feature selection based on GBC as the foundational model is proposed. This framework comprises four modules: the base model, class identification, granular-ball updating, and feature subset en hancement. Each module addresses a specific learning chal lenge: constructing the initial knowledge base, identifying open sets, transforming unknowns into knowns, and rapidly updating feature subsets, thereby enabling continual feature selection in open environments. The main contribution of this paper can be summarized as follows: 1) To the best of our knowledge, this is the first attempt to formulate and investigate the feature selection problem in an open environment with dynamically emerging known and unknown classes. Furthermore, we have refined the concept of knowledge within feature selection and defined a knowledge base, significantly enhancing the comprehensibility and univer sality of our approach. 2) A novel framework for continual feature selection on open data streams is proposed. It consists of four modules designed for the initial learning of knowledge discovery and the open learning of knowledge transfer. It effectively recognizes and learns both known and unknown classes, with its foundation on granular balls enhancing efficiency and robustness. 3) Comprehensive experiments are performed on multiple publicly available datasets covering two granular-balls models. Compared with existing methods, our method has better gen erality and effectiveness, and can perform continuous feature selection well in the open world. The rest of this paper is organized as follows. In Section II, some related feature selection methods and related notions are briefly reviewed. Section III presents the basic model and its definitions. The details of the proposed method are presented in Section IV. Section V verifies the effectiveness and efficiency of the proposed method. Section VI concludes the paper.

II. RELATED WORK

Feature selection is an effective data preprocessing technique in machine learning that aims to reduce data dimensionality by deleting redundant features, thereby improving model perfor mance. The study of feature selection has a long history and is generally considered to be a problem of searching for an optimal subset of features\[10\],\[11\]. According to the form of the training data, feature selection can be broadly classified into two categories: static and dynamic. Static methods focus on close environments and assume that important factors in the learning process hold invariant, including the features describing training and testing data never change, the number of data instances used for training and testing never dynamically increase, and all data drawn from the same distribution \[12\]. Based on this assumption, research on static feature selection methods has flourished, and many such methods have been proposed in the last three decades. However, data for real-world applications is full of dynamic changes, so there is an increasing need for feature selection methods that go beyond the limitations of closed-environments. Fortunately, with the development of technology, more and more dynamic feature selection has been proposed recently to deal with the changes of important factors in the learning process. As illustrated in Fig. 1, dynamic methods can be divided into three distinct groups based on changes in three aspects: instances, features, and feature values. The first group is for the variation of instances, which assumes that the features describing the data are fixed while the number of instances is continuously increasing. During the preliminary phase of the

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 3 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8969

Fig. 1. There are three dynamic changes in the data, and the colors red, blue, and green represent one of them.

research, the instance varied in a single increasing manner \[13\], \[14\]. For example, Liu et al. \[13\] proposed an algorithm for finding the minimal reduct, which is suitable for information systems without decision labels. To address the time complexity issues arising from incremental data, Chen et al. \[14\] presented a feature selection method grounded in variable precision rough set theory. Further research faces the dynamic increase of in stance sets with multiple instances\[15\], \[16\], \[17\]. For example, Liang et al. \[15\] developed an algorithm that uses information entropy to measure feature significance and selects significant features as the final feature subset. Zhang et al. \[16\] investigated the information entropy incremental mechanisms based on fuzzy rough set and then presented an active incremental feature selection algorithm with incoming instances. Yang et al. \[17\] addressed the issue of data increment by dynamically adding and deleting features based on relative discernibility relations and developed two incremental algorithms for fuzzy rough set feature selection. The second group is for the variation of features, which makes the exact opposite assumptions of the first group. It focuses on scenarios where the number of training instances is fixed, while the volume of features grows over time. For example, Li et al. \[18\] designed a dynamic method for updating approxi mations of rough sets based on the characteristic relation in an incomplete information system. Based on three representative entropies, Wang et al. \[19\] proposed a dynamic feature selection algorithm under the mechanism of increasing the dimensionality of data features. From the perspective of incrementally updating knowledge granulation, Qian et al.\[20\] presented an incremental feature selection algorithm when a feature set is simultaneously added to and deleted from the system. In addition, several researchers have explored online stream feature selection when features arrive as streams over time \[21\], \[22\], \[23\]. For instance, Liu et al. \[21\] proposed an online streaming feature selection method for multi-label learning based on multiple objectives. You et al. \[22\] developed an online streaming feature selection method that considers label correlation for multi-label scenarios. The third group is for the variation of feature values, which assumes that the number of instances and features are invariant while the feature values change dynamically \[24\], \[25\], \[26\], \[27\]. For example, Wang et al. \[24\] investigated the properties of entropy when adding features to information systems, proposed an entropy update mechanism, and then developed a feature selection algorithm for feature value changes. After updating the positive domain by an incremental method, Shu and Shen \[25\] presented two efficient incremental feature selection algorithms to deal with the different dynamic changes in feature values of single instance and multiple instances. By introducing the con cept of inconsistency degree in incomplete decision systems, Xie et al.\[26\]investigated an update mechanism with three strategies and further proposed an incremental feature selection algorithm framework for dynamic incomplete decision systems. Chen et al. \[27\] introduced the minimal discernibility attribute set to address attribute value variations due to coarsening and refining in reduction and approximation processes. They also developed a rough set-based decision rule update method for inconsistent decision systems, enhancing feature selection efficiency. The works discussed above share a common assumption that all class labels are available from the beginning and do not change dynamically over time. Unfortunately, this does not always hold. As with the forest disease monitor case mentioned previously, real-world applications exist in open environments, where not only known class instances but also unknown class instances will appear continuously. Consequently, this poses great challenges to existing feature selection methods, and how to build a reasonable framework for continuous feature selec tion to accommodate open environments is still an unsolved problem. To this end, we propose a continual feature selection framework for an open world where unknown classes emerge. Unlike existing methods, our method dynamically adapts to new classes and maintains robust feature selection amid changes in data distribution. It is scalable and efficient, making it suitable for real-world applications with evolving datasets.

III. BASE MODEL AND DEFINITION

As the base model in the GBCFS framework, the granular ball neighborhood rough set is very important. Here, we will introduce its related concepts and mathematical underpinnings in detail.

A. Granular-Ball Computing

Granular-ball computing (GBC) was proposed to address the issue that most current learners use a single instance as the finest granularity input, which compromises the efficiency, ro bustness, and interpretability of their learning process \[28\]. The core concept of GBC lies in the generation and representation of granular-balls, which adaptively employs granular-balls of varying sizes to represent and cover the sample space. Therefore, GBC can fit arbitrarily distributed data \[8\]. Reference \[29\] summarizes various methods for generating granular-balls, with the most common approach being based on splitting accord ing to K-means. An intuitive process for generating a type of granular-ball is depicted in Fig. 2, where the dataset consists of three classes, and the initial clustering centers are the centers of each class. Fig. 2(a) and (b) represent the results of the first and last iterations, respectively. The following is a formal definition of GBC.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 4 -->

8970 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

Fig. 2. Granular-balls generation process.

Given a dataset U = {x1,x2,...,xn}, where n repre

sents the number of instances, a set of granular-balls G = {GB1, GB2, . . . , GBm} is generated from U. The jth granular ball GBj is defined as GBj = {xi | i =1, 2,...,k}, where xi

are the samples within GBj and k is the number of samples in GBj . The standard model for GBC is shown below

f(x, α) −→ g(GB, β)

s.t. min  n k i=1 |GBi| + m + loss(GB) s.t. quality(GBi) ≥ T, (1)

where T is the threshold. f(x, α) and g(GB, β)represent the ex isting learning models that take point x and granule GB as input

respectively, where α and β are model parameters. m j=1 |GBj | represents the coverage degree of data U, m represents the total number of granular-balls, and loss(GB) is the information loss. By constraining these three key factors, the optimal granular-ball generation results can be obtained to minimize the value of the whole equation. Each granular-ball has only two parameters, center and radius, making it easy to characterize data in any dimension. Specifi cally, for each GBj , the center cj and radius rj are defined as follows:

cj = nj

i=1 ξipj , (2)

rj = max(distance(pi,cj )), (3)

where nj represents the number of data points located in GBj , and ξ denotes the weight coefficient. It is worth noting that the specific weight coefficients and distance functions may be different in different studies. In \[7\], ξ = 1 nj , and Euclidean distance is adopted as the distance function. In \[30\], ξ is equal to the Lagrange multipliers, and the Gaussian kernel is used as the distance function.

B. Granular-Ball Neighborhood Rough Sets and Feature Selection

Granular-ball neighborhood rough set was proposed to solve the problem of low efficiency of the traditional neighborhood rough set grid search for the optimal neighborhood radius \[9\]. It was also developed by mapping the low-dimensional fea ture space to the high-dimensional space, introducing a novel approach that streamlines granular generation and enhances granular stability \[30\]. Let the triplet U, A, D be the decision table, where U = {x1,x2,...,xn} denotes a non-empty finite set of objects,

and U is called the universe, A = {a1,a2,...,am} denotes a non-empty finite set of features, and D denotes a non-empty finite set of class labels. The related concepts of granular-ball neighborhood rough set are as follows: Let U, A, D be the decision table, B ⊆ A, and let G = {GB1, GB2, . . . , GBm} be the set of spheres generated by

covering U, cj and rj are the center and radius of the GBj respectively. For xi ∈ GBj , the neighborhood of xi on B is as follows:

RB(xi)= {x|∀x ∈ GBj , distanceB(x, cj ) ≤ rj} , (4)

where distanceB(x, cj ) is the distance from x to cj under the feature set B, which is consistent with the distance function in (3). Let U, A, D be the decision table, U/D = {E1,E2,..., EL}, B ⊆ A, and GBj be the jth granular ball. The generation lower approximation set of X with respect to a feature subset B is defined as

BE = { x =  lj

k=1 ξkxk|xk ∈ GBj (B),RB(xk) ⊆ Ei }

.

(5) According to the (5), the generation lower approximation of the decision feature set D with respect to a feature set B is defined as

BD = L

i=1 BE i, (6)

where BE i = {x = lj k=1 ξkxk|xk ∈ GBj (B),RB(xk) ⊆ Ei}. Therefore, the generation positive region is defined as

GP osB(D)= BD . (7)

If the generation positive domain remains unchanged after deleting a feature, then this feature can be considered as a relative redundant feature. The specific mathematical description is as follows:

GP osB−{a}(D)= GP osB(D). (8)

Interestingly, the (6) can be understood intuitively as the generation lower approximation consists of the center of a granular-ball containing only one class label. As described in (2), the centers can be virtual. In other words, the objects in the generation positive domain are generated rather than selected from existing instances. According to (8), feature selection can be achieved by sequentially examining the entire feature set A. To ensure the accuracy of feature selection, granular-balls must be rebuilt each time a relative redundant feature is deleted.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 5 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8971

TABLE I DECISION TABLE FOR ANIMAL

Fig. 3. Motivation of CFS. After adding new class data, a new feature subset is needed to represent the decision boundary.

IV. THE PROPOSED APPROACH

In this section, we first elaborate on the research motivation. Then, we formulate the problem of continual feature selection in an open world. After that, we present a detailed description of the proposed approach, including the overall framework and the four key modules.

A. Motivation

Current feature selection methods assume full knowledge of class labels, a condition rarely met in practical settings. When confronted with data containing unknown classes, existing meth ods not only fail, but the feature subsets they select may not be optimal. For instance, in a dataset distinguishing between ‘Dog’ and ‘Bird’ (as illustrated in Table I), certain features, like ‘Jump,’ may be redundant, emphasizing the need for feature selection to enhance classifier performance. Thus, selecting pivotal features (e.g., ‘Mammal’) becomes crucial for enhancing classifier efficiency, as it represents the most relevant feature subset. We assume that Mammal is the only feature selected by the evaluation function, and {M ammal} is the current optimal feature subset. Actually, each feature can be viewed as a partition in the data space. The current decision boundary, illustrated in Fig. 3(a), uses the ‘Mammal’ feature to distinguish between the ‘Dog’ and ‘Bird’ classes, achieving accurate classification. However, the introduction of new classes, such as ‘Swan’ in Fig. 3(b), alters the data distribution and challenges this boundary. While ‘Mammal’ can differentiate ‘Dog’ from ‘Swan’, it fails to separate ‘Bird’ and ‘Swan’. To address this, we incorporate ‘Swimming Abil ity’ as an additional feature, effectively distinguishing between ‘Bird’ and ‘Swan’. Consequently, the optimal feature subset for the classifier is now Mammal, Swimming Ability. Drawing from the aforementioned observations, we can reveal two phenomena: 1) The arrival of new classes often reduces the classification accuracy of a classifier using a previously optimal feature subset. 2) Enhancing this subset with additional features can improve classification accuracy for both new and existing classes. Addressing these issues in a dynamic setting highlights the importance of continuous feature selection methods, a con cept that has not been considered in previous studies. In view of this, we propose a continuous feature selection framework based on granular-ball knowledge transfer in an open environment. It introduces a continual learning paradigm and builds a knowledge base, thereby enhancing the model’s adaptability and robustness in handling streaming data.

B. Problem Formulation

To clearly describe the problem, we provide a formal defini tion of continual feature selection problem in the open world. We consider two kinds of data with d feature dimensions: one is the labeled initial data U0, whose class label is a set of l known elements D = {y1,y2,...,yl}. The other is the unlabeled data stream over T consecutive time periods,U = U1,U2,...,UT . S0 andG0 are the optimal feature subset and granular-ball set ob tained on the U0 respectively. In the time period t =1, 2,...,T, we need to identify the unlabeled data Ut arriving for the current time period, and then rapidly calculate the optimal feature subset selection St for the current all data U t = t i=0 Ui on the basis of St−1 and Gt−1. For each instance x ∈ Ut, our approach aims to identify whether it is a known or unknown class. If it is a known class, it will be assigned the label y(x) ∈ D. Otherwise, x is learned further to get a pseudo-label y (x) ∈/ D. Furthermore, for each

class y ∈ D ∪{ypseudo−label}, in order to constantly obtain the optimal feature subset in the future, its granular-ball set Gt−1 is required to be updated to Gt.

C. Framework

With the granular-ball basic model of feature selection, we propose a continual feature selection framework, as shown in Fig. 4. It comprises four key modules: Base Model, Class Identification, Granular-ball Updating, and Feature Subset En hancement. In the initial stage, the Base Model module generates a set of granular-balls and feature subsets. To facilitate effective knowledge transfer in open-environment learning, we establish a knowledge base using these initial elements. This knowledge base acts as supervisory information within the open environ ment to control risks in the open space. Definition 1: (Initial Knowledge Base) Given an original dataset U0, G = {GB1, GB2, . . . , GBm} is a set of granular balls generated onU0. Let S0 be the optimal feature subset found on U0. The initial knowledge base KB on U0 is defined as follows:

KB = {G, S0}. (9)

Upon receiving new data, our framework first activates the Class Identification module. This step involves analyzing the new data’s position relative to the granular-balls in the knowl edge base to classify it as known or unknown. Different learning strategies are then applied: known classes undergo knowledge consolidation, while unknown classes trigger the Granular-ball

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 6 -->

8972 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

Fig. 4. Framework of the proposed approach GBCFS.

Updating module. Here, clustering transforms unknown classes into known ones. Subsequently, granular-ball computing gener ates and updates new granular-balls based on clustered data, en suring the knowledge base remains current. Finally, the Feature Subset Enhancement module recalculates the optimal feature subset for this new period, updating the knowledge base to enhance future learning responsiveness and performance.

D. Class Identification

In dynamic, open environments, the continuous emergence of unlabeled data, comprising both known and unknown classes, makes traditional supervised, static models unsuitable for fea ture selection due to a lack of label information. Unknown class instances, in particular, offer knowledge beyond the model’s cur rent scope, significantly improving accuracy and generalization. Therefore, promptly and accurately identifying data in these streams is crucial for quick adaptation to environmental changes and guiding model updates. An ideal model should accurately classify known class instances while also detecting and reporting new, unseen instances among unknown class data. Technically, class identification can be seen as a process similar to anomaly detection. The challenge here is to distinguish between anomalies relative to known classes and new instances of unknown classes. Practically, it is often valid to consider unknown class instances as more “anomalous” than those from known classes, as suggested in \[31\]. Additionally, the volume of genuine anomalies is typically much smaller than that of normal data. Another significant challenge is leveraging existing knowledge for class identification efficiently without the need for extra anomaly detection modules that would complicate the basic model. As mentioned before, the granular-balls constructed on the initial data U0 can clearly describe the distribution of the current data. Their coarse-grained nature, less influenced by fine-grained instance points, contributes to their robustness. Consequently, these granular-balls are utilized as prior knowledge to assist in class identification. Building on the established concepts of granular-balls, we provide definitions for known and unknown class instances in new data: Definition 2: (Known Class and Unknown Class) Given a dataset Ut = {x1,x2,...,xn} of time period t and an original dataset U0, G = {GB1, GB2, . . . , GBm} is a set of granular balls generated on U0. For each GBj , cj and rj are the center and radius of GBj respectively. The Known Class and Unknown Class in Ut are defined as follows:

KC = {x|∀x ∈ Ut, dis(x, cj ) ≤ rj ,j =1, 2,...,m} , (10)

UC = {x|∀x ∈ Ut, dis(x, cj ) >rj ,j =1, 2,...,m} , (11)

where dis(·) is the same distance function as distance(·) in (3), and m is the number of all granular-balls. As outlined in Definition 2, we determine the class of each instance in Ut by assessing its position relative to the granular balls. This involves calculating the distance of instance x from the center of each granular-ball and comparing these distances to the respective granular-ball radii. If the distance to all granular balls exceeds their radii, x is classified as an unknown class instance. Conversely, if x is within the radius of any granular ball, it is identified as a known class instance, adopting the class label of that granular-ball.

E. Granular-Ball Updating

Upon identifying known class instances KC and unknown class instances UC, it is crucial to update the model to enhance its adaptability for future data. The challenge lies in enhancing adaptability without compromising the performance of known classes. Employing experts to label new data for merging and retraining would incur significant labeling, computational, and storage costs. A more efficient approach involves localized

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 7 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8973

refinements to accommodate new data, avoiding extensive global alterations. To this end, we have devised distinct process ing strategies for known and unknown class instances, aiming to both reinforce existing knowledge and integrate new knowledge. Given the minor impact of a few new instances of known classes on the overall data distribution, there’s no need to re construct existing granular-balls in the knowledge base. There fore, these new known class instances are integrated into their corresponding granular-balls, as defined in Definition 2. For example, if a known class instance xi falls within the radius of a granular-ball GBj , it is incorporated into GBj . This enhances the sample space representation of GBj and aids in the knowl edge consolidation for known classes. Notably, the addition of xi to GBj does not immediately update the granular-ball’s center and radius. Instead, xi is considered in subsequent calculations for feature redundancy, based on the purity of the granular-ball. The process of updating a granular ball with a known class instance is defined as follows: Definition 3: (Known Class Updating Granular-ball) Let GB be a granular-ball in the knowledge base, and let x be a new known class instance whose distance to the center of GB is less than the radius of GB. For x, the update for GB is as follows:

GB = GB ∪{x}. (12)

Another challenge in an open environment is converting un known class data into known classes and updating the knowledge base accordingly. Instances that do not belong to any existing granular-ball are deemed unknown class data. The ideal method for updating the knowledge base involves creating granular-balls for these unknown instances. However, the absence of super visory information complicates the identification of specifics, like the exact number and true labels of these unknown classes, preventing the direct construction of label-based granular-balls. To address this challenge, clustering and setting pseudo-labels are used in this module. The process begins with clustering the unknown instances and grouping them based on similarities. Each cluster is then assigned a unique pseudo-label, distinct from existing known class labels. Utilizing the granular-ball generation method we previously described, granular-balls are created for each cluster. These new granular-balls are then seamlessly integrated into the existing knowledge base, ensuring its effective update. The process for updating granular-balls with unknown class instances is defined as follows: Definition 4: (Unknown Class Updating Granular-ball) Let U = {x1,x2,...,xn} be the new unknown class instances, and let C = {C1, C2,..., Cn} be the clustering result, and Ci is a cluster. Gnew is a set of granular-balls generated on C and Gori is a set of existing granular-balls in the knowledge base. For U , the update of the granular-balls in the knowledge base is as follows:

Gall = Gori ∪ Gnew. (13)

The effectiveness of our granular-balls is closely linked to the quality of clustering. Specifically, the accuracy of granular-ball construction improves when the number of clusters approxi mates the actual number of distinct data labels. Consequently, density-based clustering methods are preferred in our frame work, as they do not require pre-specifying the number of clus ters, unlike methods such as k-means. In our upcoming experi ments, we will utilize DBSCAN \[32\], a density-based clustering algorithm, to demonstrate the efficacy of this approach.

F. Feature Subset Enhancement

As discussed above, new class instances will constantly emerge in an open and dynamic environment, and class labels play a crucial role in selecting the optimal feature subset for granular-ball neighborhood rough sets. Since there is no prior research on this problem, it becomes imperative to propose a continuous feature selection method. Such a method would enable rapid updates to the optimal feature subset and optimize the knowledge base for each period, addressing the dynamic nature of the data. Continuous feature selection lies in investigating the dynamic pattern of the optimal feature subset before and after the class is increased. Our motivation analysis and extensive experimental results reveal a key finding: with the addition of new classes, incorporating minimal new features into the existing optimal subset often yields the best results for the current period. Theo retically, while the previous optimal subset effectively delineates the decision boundary among known classes, the introduction of a new class necessitates additional boundaries for distinc tion. Hence, supplementary features are used to represent this additional decision boundary. Definition 5: (Feature Subset Dynamic Pattern) Given an initial decision table U0,A0,D0 in period t0 and an unlabeled data stream U1 over t1 consecutive time periods. Let S0 be the optimal feature subset found on U0. L = A − S0 is the unselected candidate feature subset in the t0 period. The optimal feature subset on U0 ∪ U1 in period t1 is defined as

S1 = S0 ∪ B,B ⊆ L

s.t. GP osS0∪B = GP osA

s.t. GP osS0∪B−{a} = GP osS0∪B,a ∈ B, (14)

where GP osA is the generated positive domain of all features A on data U0 ∪ U1, and GP osS0∪B is the generated positive domain of feature subset S0 ∪ B. The combination of condi tions GP osS0∪B = GP osA and GP osS0∪B−{a} = GP osS0∪B entails that S0 ∪ B represents the relative reduction of A as defined in \[9\]. As described in Definition 5, the optimal feature subset S1 of period t1 is obtained based on time period T0. Specifically, S1 is composed of the optimal subset S0 from T0 and an additional feature B from the candidate features. Because the generated positive domain can be utilized to stably determine whether a feature should be removed. Consequently, this allows for the efficient and accurate selection of feature B. When new unknown classes are encountered during the cur rent period, the process of quickly selecting the optimal feature subset can be roughly divided into three steps. First, based on the optimal feature subset in the knowledge base, the remaining features are considered a candidate subset. These candidate fea tures, while redundant for known classes, might hold essential

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 8 -->

8974 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

information for the new classes. Next, we evaluate the impor tance of each candidate feature. This involves assessing feature redundancy based on the granular-balls in the knowledge base and (8). Specifically, feature a in the candidate subset is deleted, then the granular-balls on A −{a} are reconstructed, and the positive domain is calculated by (6), where A represents all features. If the positive domain generated undergoes significant changes before and after feature deletion, the feature is deemed important; otherwise, it is considered redundant. In this way, all features in the candidate subset are examined sequentially. Fi nally, the knowledge base is updated to maintain its effectiveness and adaptability to future data.

G. Algorithm Design

The GBCFS algorithm consists of two primary stages. The first stage involves constructing an initial knowledge base using the granular-ball neighborhood rough set. This process starts with creating a set of granular-balls that cover the entire initial dataset using any granular-ball generation method. Then, the positive domain is calculated to identify and remove relatively redundant features, resulting in the optimal feature subset for the initial dataset. Through these findings, the initial knowledge base consisting of constructed granular-balls and optimal feature subsets is obtained. Detailed steps for this stage are provided in lines 2-8 of Algorithm 1. In the second stage, the algorithm focuses on handling both known and unknown class instances in new data, guided by the existing knowledge base. Known class instances are integrated into their corresponding granular-balls, while unknown classes are clustered and assigned pseudo-labels, facilitating their tran sition from unknown to known. New granular-balls are then generated for these pseudo-labeled unknown class instances. These granular-balls are added to the knowledge base, enrich ing it with new information and thus continuously improving the model’s generalization capabilities. The final step involves assessing each candidate feature sequentially, using the positive domain generated from the knowledge base. The changes in this positive domain guide the efficient finding of the optimal feature subset for the current period. This open learning phase is detailed in lines 10-23 of Algorithm 1. The time complexity analysis is as follows. During the initial learning phase, the complexity of the base model is O(|U0|), where |U0| denotes the number of objects in the initial dataset. In the open learning phase, for each new period data Ut, the complexity of the class recognition module is O(|Ut|); the complexity of the DBSCAN clustering in the granular ball update module, which uses a spatial index structure, is O(|Ut| log |Ut|), and the complexity of granular-ball construc tion is O(|Ut|); the complexity of the feature enhancement module is also O(|Ut|). Therefore, the overall complexity of GBCFS is O(max(|U0|, |Ut| log |Ut|)), depending on the actual sizes of |U0| and |Ut|.

V. EXPERIMENTS

In this section, we conduct a series of experiments on some real-world datasets to demonstrate the effectiveness and Algorithm 1: GBCFS.

efficiency of the proposed method, especially in terms of the effectiveness of the feature subspace and the efficiency of the feature selection. Furthermore, the superiority of our method is further verified by taking the results of state-of-the-art feature selection methods on static data as the performance upper bound and comparing with them. All algorithms were performed with the same software and hardware configuration (CPU: AMD Ryzen 7 4800H @2.90 GHz; RAM: 16 GB; Windows 10; Python 3.8). The source code for the experiments is available at https://github. com/diadai/CFS.

A. Benchmark Datasets

We conducted experiments using 15 diverse datasets from the UCI database, including Zoo, Lymphography, Glass, Heart2, Soybean, Anneal, Derm, Vehicle, Segmentation, Pendigits, Dry Bean, Letter, Sensorless, and Har. These datasets, originating from various application domains, differ in the number of classes and features. The detailed description of each dataset is summa rized in Table II.

B. Base Model

Our method is highlighted as a continuous feature selection framework designed for dynamic settings rather than an isolated model. It is flexible enough to integrate any GBC method as the

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 9 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8975

TABLE II DATASET

underlying model. Demonstrating the framework’s flexibility, two primary granular-ball models are adopted. GBNRS \[9\]: As a representative method of GBC, it is also the first method to apply granular-balls to rough sets for feature se lection. It adaptively constructs granular-balls of different sizes and uses their radius as the neighborhood radius, overcoming the parameter adjustment cost caused by the fixed neighborhood radius of the traditional neighborhood rough set. HNRS \[30\]: As a representative method for ordered granular ball generation, it is a state-of-the-art neighborhood rough-set model for large datasets. It maps the original feature space of the data to a high-dimensional feature space through the kernel function and finds the minimum hypersphere for each class, bringing the instances of the same class closer and making the decision boundary clearer.

C. Baselines

Since this paper is the first to study continual feature selection in the open world, there are no other complete and compa rable approaches for this task as the baseline. Therefore, in order to verify the capability and effectiveness of our proposed framework, we adopt the state-of-the-art static feature selection methods as the baseline. Meanwhile, for fairness and compre hensiveness, our method will be performed on streaming data. For each baseline method, its officially released code is reim plemented. The details of the baseline methods are listed as follows: Allfeatures: All original features are employed to be compared with. NSI \[33\]: It comprehensively takes both upper and lower ap proximations into the feature evaluation function and proposes neighborhood self-information. It is a state-of-the-art algorithm that improves on the classic NRS algorithm in terms of feature selection effectiveness. 3WS-RAR \[34\]: It is a feature selection algorithm suitable for large-scale data presented based on the proposed three-way sampling method and combined with neighborhood rough sets. It is a state-of-the-art feature selection method that enhances the classic NRS algorithm in large-scale data processing. GIRM \[35\]: It quantitatively measures the computational cost of various models by inducing multiple indistinguishable re lations and proposes a granular structure. However, unlike the granular-ball method, this granular structure is used to accelerate traditional positive domain calculations.

D. Experiments Settings

Dynamic Settings: For the 15 datasets without timestamps, we simulated scenarios in which data classes dynamically change in an open environment. Each dataset is randomly divided into initial and new data parts. To ensure diversity, these two parts are set based on different proportions of the total number of classes in the dataset. The initial part contains either 30% or 60% of total classes, adjusted for decimals by rounding down. New data streams are set at 10% or 40%, rounding up if the product is a decimal. For instance, the Zoo dataset underwent four dynamic scenarios, pairing different initial and new data ratios: (30%, 10%), (30%, 40%), (60%, 10%), and (60%, 40%). In the (30%, 10%) scenario, we experienced seven periods, each introducing varying class counts: (2, 1, 1, 1, 1, 1, 1). This setup started with two classes at period T0 and added one new class in each following period until T6. Initially, only the class labels at T0 are known, while the labels from T1 to T6 are unknown. Parameter Settings: For experiments involving NSI and 3WS RAR, the authors’ provided source code is employed, with neighborhood radii being finely tuned between (0, 1) by in crements of 0.025 for optimal performance. We independently implement GIRM’s algorithm, adjusting its neighborhood radius from 0.01 to 0.2 at intervals of 0.02, as recommended by the original study for superior outcomes. Our framework incorpo rates the DBSCAN clustering method, setting the neighborhood radius at 0.3 and the minimum core objects at 10. The 2-means clustering algorithm is selected for the GBNRS model. Gaussian kernel parameters in the HNRS model align with recommenda tions from \[30\]. Consistent with insights from \[36\], purities over 0.65 in granular-balls are considered valuable for classification, prompting us to adjust the purity threshold for baseline models from 0.65 to 1 in 0.1 steps. Evaluation Metrics: The experiments focus on confirming our framework’s effectiveness and efficiency. We measure ef fectiveness through classification accuracy, F1-score, anomaly detection performance, and t-SNE visualizations of the selected feature subsets. Efficiency is assessed by the average execution time over ten trials on a single device.

E. Effectiveness

This subsection conducts a comparative analysis of the feature subsets selected by the GBCFS-HNRS and GBCFS-GBNRS algorithms in dynamic scenes with the feature subsets selected by the other three methods and the complete feature set in static scenes. We optimized the parameters of each dataset via grid search, selecting the highest accuracy for each algo rithm’s results. Three classifiers, kNN, SVM and DT, are used here for verification. The experimental results are shown in Tables III–V, with the highest values highlighted in bold and

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 10 -->

8976 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

TABLE III CLASSIFICATION ACCURACY OF KNN WITH DIFFERENT FEATURE SELECTION ALGORITHMS

TABLE IV CLASSIFICATION ACCURACY OF SVM WITH DIFFERENT FEATURE SELECTION ALGORITHMS

asterisks indicating that the results are limited by memory capac ity. The “±” symbol denotes the standard deviation of accuracy in ten-fold cross-validation, with higher values indicating more volatility. Additionally, “Ave.” displays the average accuracy of each algorithm across 15 datasets, while “Opt.” indicates the frequency with which each algorithm achieves the highest accuracy. Tables III–V list the classification accuracies of various com parison algorithms on the three classifiers. Notably, the subset of generated features should exhibit either unchanged or improved classification accuracy on the classifier compared to using all features. The tabular data demonstrates that, in the majority of cases, the subsets selected by our method not only valid feature subsets of the original features but also exhibit superior accuracy compared to other feature selection methods. One of the reasons is that the basic model of our framework is the granular-ball method, which adaptively granulates data to gen erate appropriate neighborhood radii, thereby circumventing the heterogeneous transmission phenomena caused by fixed neigh borhood radii. Additionally, the adoption of coarser granularity through granular-ball models enhances robustness against noise points or outliers in proximity to decision boundaries. Thus, in comparison to conventional NRS approaches, our GBCFS HNRS and GBCFS-GBNRS exhibit markedly improved per formance. The analysis of the GBCFS-HNRS and GBCFS-GBNRS methods, as shown in Tables III to V, suggests that better out comes are achieved in the open learning phase when more data is added in each period, given the same initial learning stage data. This improvement may be attributed to the fact that dynamically adding data in small proportions can result in certain periods where only one class of data is added, which is then clustered into the same pseudo-label cluster by DBSCAN. Then, this leads to an early stopping of the granular ball generation process due to easily reaching the purity threshold, resulting in overly large granular balls. Ultimately, the dynamically generated positive domain in the feature subset dynamic pattern is more prone to change, leading to a feature subset that is closer to the original features but not truly lean enough. Moreover, in most instances, when the increase ratio is the same, experimental outcomes are marginally superior with 60% of the initial data compared to 30%. Fortunately, both different initial data settings result in efficient subsets of features in comparison to all features. This indicates that our method does not overly rely on the volume

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 11 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8977

TABLE V CLASSIFICATION ACCURACY OF DT WITH DIFFERENT FEATURE SELECTION ALGORITHMS

Fig. 5. Comparison of different feature selection algorithms on classification F1-score of kNN. The y-axis indicates the F-score value, while the x-axis displays the comparison methods in order: Allfeatures, 3WS-RAR, NSI, GIRM, followed by our two methods under four dynamic settings: (30%, 10%), (30%, 40%), (60%, 10%), and (60%, 40%), moving left to right.

of initial data, demonstrating its generalizability. Therefore, in practical applications, it is recommended to extend the data collection period to increase the volume of data for a new period, thereby achieving better results. To avoid the impact of instance imbalance on classification accuracy in some datasets, we also compared the classification F1-score of different methods on kNN. Box plots are used to visually analyze the experimental results, as shown in Fig. 5. The comparative method is denoted in blue, whereas our GBCFS HNRS and GBCFS-GBNRS methods are illustrated in red and green, respectively. The yellow line in the box plot represents the median of ten F1-scores, while the upper and lower limits indicate the maximum and minimum values. The box’s length signifies the F1-scores’ variance, where longer boxes suggest more significant fluctuations. Intuitively, our methods surpass the comparison methods in F1-score on the majority of datasets and demonstrate better stability. In addition to classification accuracy, we assessed the efficacy of our method through the lens of four anomaly detection meth ods, aiming to validate the utility of the feature subset generated by our approach in an open environment for anomaly detection. The experimental results are shown in Table VI. The table

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 12 -->

8978 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

TABLE VI DETECTION ACCURACY OF DIFFERENT ANOMALY DETECTION ALGORITHMS BEFORE AND AFTER FEATURE SELECTION

Fig. 6. Visualization of t-SNE on the Derm dataset. Each color in the t-SNE plot represents a class. (a) illustrates the original data distribution, while figures (b), (c), and (d) depict the data distributions for the optimal feature subsets across various periods in the data stream.

shows that in most cases, the four anomaly detection methods maintain or improve the original anomaly detection accuracy on the feature subsets we selected. Specifically, our method works best on One-Class SVM, improving the original anomaly detection accuracy on multiple datasets. In the Isolation Forest method, we maintain the same accuracy as the original features. For the Local Outlier Factor method, the accuracy has slightly decreased on some datasets, yet this reduction was kept within a 0.07 range. Overall, these results substantiate the effectiveness of our method. As shown in Fig. 6, we visualized the data distribution to intuitively assess the effectiveness of the selected feature subsets based on decision boundaries. The class dynamics for the Derm dataset were set to (30%, 40%), corresponding to (2, 3, 1). t SNE visualizations also indicate that our method maintains clear decision boundaries for each class across periods, despite the continuous increase of unknown classes, exemplifying the ideal behavior for this problem. This suggests that our framework, despite its simplicity, effectively agglomerates samples of each class in the feature space, thereby validating the effectiveness of the chosen feature subsets.

F. Efficiency

The explosion of feature combinations poses a challenge for all rough set methods. Although HNRS and GBNRS improve rough set efficiency through point set calculation, further op timization is needed in the open environment. To address this, we introduced a knowledge base into our GBCFS-HNRS and GBCFS-GBNRS methods to enhance efficiency through knowl edge transfer, avoiding redundant computations on existing data when new data arrives. Therefore, in this subsection, we com pared the average execution times of the original HNRS and GB NRS methods with our improved versions over multiple datasets. We conducted ten repetitions of each experiment on four selected datasets: Soybean, Pendigits, Letter, and Sensorless, chosen for their ample instances and classes. Each dataset was initially processed with 30% of its classes, gradually increasing by 10% each period until all classes were covered. The time comparison is shown in Fig. 7. The figure in tuitively shows that the running time of GBCFS-HNRS and GBCFS-GBNRS is significantly lower than that of HNRS and GBNRS, respectively, and the time consumption in different periods is very stable. Because the original HNRS and GBNRS lack continuous feature selection capabilities, they must be run from scratch whenever new data is introduced. Therefore, in comparison, the runtime time of the original HNRS and GBNRS methods increased significantly with the addition of new classes of data. Specifically, our method saves about ten times the time cost of the original granular-ball method when each data set completes the run. In particular, for the GBNRS method, GBCFS-GBNRS can reduce the time overhead from nearly 10,000 seconds on the sensorless dataset to about 1,300 seconds. Therefore, the GBCFS framework based on the knowledge base significantly improves the operating efficiency of the original granular-ball algorithms.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 13 -->

CAO et al.: OPEN CONTINUAL FEATURE SELECTION VIA GRANULAR-BALL KNOWLEDGE TRANSFER 8979

Fig. 7. Running time curves of the granular-ball method under our framework and the original method as the number of classes increases. The ordinate shows time in seconds, and the abscissa shows the number of classes per period.

VI. CONCLUSION

### Feature selection is widely employed in data preprocessing.

### Current feature selection methods assume that all class labels are

### known in advance, neglecting the potential for unknown classes

### to appear in open environments. This paper proposes a novel

### continual feature selection framework, namely GBCFS, which

### combines the advantages of continual learning and granular-ball

### computing, which consists of two learning stages. The first

### stage builds a basic knowledge base through a multi-granularity

### representation of granular-ball to mitigate risks in open environ

### ments. The second stage first uses the previously learned particle

### knowledge stage to identify unknowns, and then updates and

### consolidates the knowledge base for granular-ball knowledge

### transfer. Furthermore, an optimal feature subset mechanism is

### designed to quickly select the optimal feature subset for the

### new period. Finally, the effectiveness and efficiency of this

### framework are validated through experiments. Future work in

### cludes more effectively constructing granular-balls that clearly

### delineate data distributions for identified unknown classes, and

### more efficiently integrating new and old knowledge within the

### knowledge base.

REFERENCES

\[1\] J. Zhu, Y. Liu, C. Wen, and X. Wu, “DGDFS: Dependence guided dis criminative feature selection for predicting adverse drug-drug interaction,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 1, pp. 271–285, Jan. 2022. \[2\] M. You, A. Yuan, M. Zou, D. He, and X. Li, “Robust unsupervised feature selection via multi-group adaptive graph representation,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 3, pp. 3030–3044, Mar. 2023. \[3\] P. Maji, “A rough hypercuboid approach for feature selection in approxi mation spaces,” IEEE Trans. Knowl. Data Eng., vol. 26, no. 1, pp. 16–29, Jan. 2014. \[4\] Z. Zhou, “Open-environment machine learning,” Nat. Sci. Rev., vol. 9, no. 8, 2022, Art. no. nwac123. \[5\] R. Aljundi, K. Kelchtermans, and T. Tuytelaars, “Task-free continual learning,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2019, pp. 11254–11263. \[6\] M. Mundt, Y. Hong, I. Pliushch, and V. Ramesh, “A wholistic view of continual learning with deep neural networks: Forgotten lessons and the bridge to active and open world learning,” Neural Netw., vol. 160, pp. 306–336, 2023. \[7\] S. Xia et al., “An efficient and accurate rough set for feature selection, classification, and knowledge representation,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 8, pp. 7724–7735, Aug. 2023. \[8\] J. Xie, W. Kong, S. Xia, G. Wang, and X. Gao, “An efficient spectral clustering algorithm based on granular-ball,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 9, pp. 9743–9753, Sep. 2023. \[9\] S. Xia, H. Zhang,W. Li, G.Wang, E. Giem, and Z. Chen, “GBNRS: A novel rough set algorithm for fast adaptive attribute reduction in classification,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 3, pp. 1231–1242, Mar. 2022. \[10\] C. Wang, Q. Hu, X. Wang, D. Chen, Y. Qian, and Z. Dong, “Feature se lection based on neighborhood discrimination index,” IEEE Trans. Neural Netw. Learn. Syst., vol. 29, no. 7, pp. 2986–2999, Jul. 2018. \[11\] G. Roffo, S. Melzi, U. Castellani, A. Vinciarelli, and M. Cristani, “Infinite feature selection: A graph-based feature filtering approach,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 43, no. 12, pp. 4396–4410, Dec. 2021. \[12\] S. Wang, F. Nie, Z. Wang, R. Wang, and X. Li, “Outliers robust unsu pervised feature selection for structured sparse subspace,” IEEE Trans. Knowl. Data Eng., vol. 36, no. 3, pp. 1234–1248, Mar. 2024. \[13\] Z. Liu, “An incremental arithmetic for the smallest reduction of attributes,” Acta Electronica Sinica, vol. 27, no. 11, pp. 96–98, 1999. \[14\] D. Chen, Y. Yang, and Z. Dong, “An incremental algorithm for attribute reduction with variable precision rough sets,” Appl. Soft Comput., vol. 45, pp. 129–149, 2016. \[15\] J. Liang, F. Wang, C. Dang, and Y. Qian, “A group incremental approach to feature selection applying rough set technique,” IEEE Trans. Knowl. Data Eng., vol. 26, no. 2, pp. 294–308, Feb. 2014. \[16\] X. Zhang, C. Mei, D. Chen, Y. Yang, and J. Li, “Active incremental feature selection using a fuzzy-rough-set-based information entropy,” IEEE Trans. Fuzzy Syst., vol. 28, no. 5, pp. 901–915, May 2020. \[17\] Y. Yang, D. Chen, H. Wang, and X. Wang, “Incremental perspective for feature selection based on fuzzy rough sets,” IEEE Trans. Fuzzy Syst., vol. 26, no. 3, pp. 1257–1273, Jun. 2018. \[18\] T. Li, D. Ruan, W. Geert, J. Song, and Y. Xu, “A rough sets based characteristic relation approach for dynamic attribute generalization in data mining,” Knowl.-Based Syst., vol. 20, no. 5, pp. 485–494, 2007. \[19\] F. Wang, J. Liang, and Y. Qian, “Attribute reduction: A dimension incre mental strategy,” Knowl.-Based Syst., vol. 39, pp. 95–108, 2013. \[20\] W. Qian, W. Shu, and C. Zhang, “Feature selection from the perspective of knowledge granulation in dynamic set-valued information system,” J. Inf. Sci. Eng., vol. 32, no. 3, pp. 783–798, 2016. \[21\] J. Liu, Y. Lin, J. Du, H. Zhang, Z. Chen, and J. Zhang, “ASFS: A novel streaming feature selection for multi-label data based on neighborhood rough set,” Appl. Intell., vol. 53, no. 2, pp. 1707–1724, 2023. \[22\] D. You et al., “Online multi-label streaming feature selection with label correlation,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 3, pp. 2901–2915, Mar. 2023. \[23\] X. Yan, A. Homaifar, M. Sarkar, B. Lartey, and K. D. Gupta, “An online unsupervised streaming features selection through dynamic fea ture clustering,” IEEE Trans. Artif. Intell., vol. 4, no. 5, pp. 1281–1292, Oct. 2023.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 14 -->

8980 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 36, NO. 12, DECEMBER 2024

\[24\] F. Wang, J. Liang, and C. Dang, “Attribute reduction for dynamic data sets,” Appl. Soft Comput., vol. 13, no. 1, pp. 676–689, 2013. \[25\] W. Shu and H. Shen, “Incremental feature selection based on rough set in dynamic incomplete data,” Pattern Recognit., vol. 47, no. 12, pp. 3890– 3906, 2014. \[26\] X. Xie and X. Qin, “A novel incremental attribute reduction approach for dynamic incomplete decision systems,” Int. J. Approx. Reasoning, vol. 93, pp. 443–462, 2018. \[27\] H. Chen, T. Li, C. Luo, S. Horng, and G. Wang, “A rough set-based method for updating decision rules on attribute values’ coarsening and refining,” IEEE Trans. Knowl. Data Eng., vol. 26, no. 12, pp. 2886–2899, Dec. 2014. \[28\] S. Xia, X. Dai, G. Wang, X. Gao, and E. Giem, “An efficient and adaptive granular-ball generation method in classification problem,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 4, pp. 5319–5331, Apr. 2024. \[29\] S. Xia, G. Wang, and X. Gao, “Granular ball computing: An efficient, robust, and interpretable adaptive multi-granularity representation and computation method,” 2023, arXiv:2304.11171. \[30\] Y. Fang, X. Cao, X. Wang, and F. Min, “Hypersphere neighborhood rough set for rapid attribute reduction,” inProc. Pacific-Asia Conf. Knowl. Discov. Data Mining, Springer, 2022, pp. 161–173. \[31\] X. Mu, K. M. Ting, and Z. Zhou, “Classification under streaming emerging new classes: A solution using completely-random trees,” IEEE Trans. Knowl. Data Eng., vol. 29, no. 8, pp. 1605–1618, Aug. 2017. \[32\] M. Ester et al., “A density-based algorithm for discovering clusters in large spatial databases with noise,” in Proc. 2nd Int. Conf. Knowl. Discov. Data Mining, 1996, pp. 226–231. \[33\] C. Wang, Y. Huang, M. Shao, Q. Hu, and D. Chen, “Feature selection based on neighborhood self-information,” IEEE Trans. Cybern., vol. 50, no. 9, pp. 4031–4042, Sep. 2020. \[34\] Y. Fang, X. Cao, X. Wang, and F. Min, “Three-way sampling for rapid attribute reduction,” Inf. Sci., vol. 609, pp. 26–45, 2022. \[35\] J. Fan, Y. Jiang, and Y. Liu, “Quick attribute reduction with generalized indiscernibility models,” Inf. Sci., vol. 397, pp. 15–36, 2017. \[36\] Q. Zhang et al., “Incremental learning based on granular ball rough sets for classification in dynamic mixed-type decision system,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 9, pp. 9319–9332, Sep. 2023.

Xuemei Cao received the MS degree from Southwest Petroleum University, Chengdu, China, in 2022. Now she is working toward the PhD degree with the School of Computing and Artificial Intelligence, Southwest ern University of Finance and Economics. She has published a few papers in the Pattern Recognition, Information Sciences, etc. Her main research inter ests include feature selection, continual learning, and machine unlearning.

Xin Yang (Member, IEEE) received the PhD degree in computer science from Southwest Jiaotong Univer sity, Chengdu, China. He is currently a professor with the School of Computing and Artificial Intelligence, Southwestern University of Finance and Economics. He has authored more than 70 research papers in refereed journals and conferences. His research in terests include machine learning, continual learning, and multi-granularity learning. Shuyin Xia (Member, IEEE) received the BS and MS degrees in computer science from the Chongqing University of Technology in China, in 2008 and 2012, respectively, and the PhD degree from the College of Computer Science, Chongqing University, China. Since 2015, he has been working with the Chongqing University of Posts and Telecommunications, China, where he is currently an associate professor and a PhD supervisor. His research interests include data mining and label noise detection. His research results have expounded at many prestigious journals, such as NIPS, IEEE Transactions on Knowledge and Data Engineering.

Guoyin Wang (Senior Member, IEEE) received the BS, MS, and PhD degrees from Xi’an Jiaotong Uni versity, Xi’an, China, in 1992, 1994, and 1996, re spectively. He was with the University of North Texas, and the University of Regina, Canada, as a visiting scholar during 1998–1999. Since 1996, he has been with the Chongqing University of Posts and Telecom munications, where he is currently a professor, and the director of the Chongqing Key Laboratory of Computational Intelligence. He was appointed as the vice-president of Chongqing University of Posts and Telecommunications, and has more than 200 reviewed research publications. His research interests include rough set, granular computing, knowledge technology, data mining, neural network, and cognitive computing.

Tianrui Li (Senior Member, IEEE) received the BS, MS, and PhD degrees from Southwest Jiaotong Uni versity, Chengdu, China, in 1992, 1995, and 2002, respectively. He was a post-doctoral researcher with Belgian Nuclear Research Centre, Mol, Belgium, from 2005 to 2006, and a visiting professor with Hasselt University, Hasselt, Belgium, in 2008; the University of Technology, Sydney, Australia, in 2009; and the University of Regina, Regina, Canada, in 2014. He is currently a professor and the director of the Key Laboratory of Cloud Computing and Intelli gent Techniques, Southwest Jiaotong University. He has authored or co-authored more than 300 research papers in refereed journals and conferences. His research interests include Big Data, machine learning, data mining, granular computing, and rough sets.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:11:08 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

