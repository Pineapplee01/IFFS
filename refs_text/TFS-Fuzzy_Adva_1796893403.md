<!-- Page 1 -->

IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026 1673

# Fuzzy Advantage Granular Ball Rough Set

# for Feature Selection via Deep

# Reinforcement Learning

Hanbo Liang, Yupeng Cao, Yisheng An , Member, IEEE, Weiping Ding , Senior Member, IEEE,

### and Xiangmo Zhao

Abstract—Feature selection is a critical step in data mining, with the granular ball rough set model widely applied in this area. How ever, the randomness issue during the initialization of the existing fuzzy granular ball rough set algorithm may lead to the loss of sam ples during the feature measurement process. In addition, it also lacks consistency in handling fuzzy samples in different regions of the granular ball, which further weakens the classification perfor mance of high-dimensional fuzzy data. To this issue, we propose a fuzzy advantage granular ball rough set feature selection algorithm via deep reinforcement learning. First, to reduce the randomness in the generation process of granular balls, the center generation method is optimized by defining sample aggregation degree and spacing. Second, to enhance feature credibility, the granular ball advantage degree is constructed and integrated with purity to evaluate feature importance. Third, to improve the handling of fuzzy samples, a deep reinforcement learning mechanism is intro duced to uniformly process the fuzzy samples. Finally, a feature selection algorithm (FGFSD) suitable for high-dimensional fuzzy data is proposed. Evaluated on 20 benchmarks, FGFSD achieves a feature reduction rate of 65% on low-dimensional datasets and up to 99.6% on high-dimensional datasets. Furthermore, it attains a mean accuracy of 0.9459, surpassing the suboptimal feature selection method’s 0.9013 by 4.95% .

Index Terms—Advantage relation (AR), deep reinforcement learning (DRL), feature selection, granular ball, high-dimensional data.

Received 27 November 2025; revised 27 January 2026; accepted 24 February 2026. Date of publication 3March 2026; date of current version 5May 2026. This work was supported in part by the National Natural Science Foundation of China under Grant 52572492, in part by the National Key Research and Development Program of China under Grant 2024YFE0202700, in part by the National Natural Science Foundation of China under Grant 62576178 and Grant U2433216, in part by the Natural Science Foundation of Jiangsu Province under Grant BK20231337, and in part by the Modern Agricultural Machinery Equipment and Technology Extension Project of Jiangsu Province under Grant NJ2024-06. Recommended by Associate Editor Z. Cao. (Corresponding authors: Yisheng An; Weiping Ding.) Hanbo Liang, Yupeng Cao, Yisheng An, and Xiangmo Zhao are with the School of Information Engineering, Chang’an University, Xian 710000, China (e-mail: lhbb@chd.edu.cn; ypcao@chd.edu.cn; aysm@chd.edu.cn; xmzhao@chd.edu.cn). Weiping Ding is with the School of Artificial Intelligence and Computer Science, Nantong University, Nantong 226019, China, and also with the Faculty of Data Science, City University of Macau, Macau 999078, China (e-mail: dwp9988@163.com). This article has supplementary downloadable material available at https://doi.org/10.1109/TFUZZ.2026.3670185, provided by the authors. Digital Object Identifier 10.1109/TFUZZ.2026.3670185 I. INTRODUCTION

CURRENTLY, classifying high-dimensional fuzzy data is a key challenge in the field of data mining \[1\]. Feature selection, an important dimensionality reduction technique, is primarily categorized into three strategies: filter, wrapper, and embedded methods. Feature selection via filter evaluates feature subsets using specific criteria and, due to its independence from classifiers, offers strong generalizability and scalability \[2\], \[3\], \[4\], \[5\]. Therefore, this article adopts a feature selection via filter strategy for the study. The granular ball computing, as an efficient and robust granu lar computing model, has been widely applied in data classifica tion \[6\], \[7\]. Xia et al. \[8\] proposed a granular ball generation al gorithm based on a partitioning strategy. However, it ignores the fuzzy samples within the granular ball, consequently affecting classification accuracy. Cheng et al. \[9\] introduced an enhanced granular ball generation method that precisely identifies the centers of sample groups. However, it performs poorly when handling high-dimensional data. Cheng et al. \[10\] proposed an unsupervised granular ball generation method based on k-means, enhancing the quality of the granular ball through a sample den sity strategy, but it cannot process fuzzy samples. In summary, current granular ball initialization methods are overly random and neglect the relationships between samples, which may result in sample loss. To this issue, a novel center determination method based on sample aggregation and intersample spacing is defined, enhancing the stability of granular ball initialization. In recent years, the application of granular ball rough sets in high-dimensional data dimensionality reduction has been increasingly explored \[11\], \[12\]. Xia et al. \[13\] proposed the granular ball neighborhood rough set model, which represents knowledge using equivalence classes. However, its classification accuracy decreases when the sample size is small. Yang et al.\[14\] improved the model by threshold setting and quality evaluation to enhance classification accuracy, but it did not include an optimal sequence guidance mechanism, making it unsuitable for fuzzy data. Zhang et al. \[15\] introduced a new granular ball quality index to improve decision-making capabilities in high-dimensional data, but it is limited by the k-value setting, resulting in feature redundancy. In summary, although existing studies have enhanced the robustness and adaptability of granu lar ball rough sets, they have ignored feature preference, leading

1941-0034 © 2026 IEEE. All rights reserved, including rights for text and data mining, and training of artificial intelligence and similar technologies. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 2 -->

1674 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

to redundant features. To this issue, a fuzzy advantage granular ball rough set model is proposed, with a feature preference mechanism incorporated to comprehensively evaluate feature importance. The fuzzy granular ball rough set is a feature selection method used for handling fuzzy samples, which adapts to fuzzy samples by adjusting the neighborhood radius \[16\], \[17\]. Sun et al. \[2\] introduced a fuzzy ball neighborhood rough set, but it ignored the fuzzy samples at the boundaries, which impacts classification accuracy. Sun and Zhu \[18\] constructed a fuzzy neighborhood ball rough set and introduced the concept of dependence but overlooked the issue of fuzzy samples. Qian et al. \[19\] proposed a fuzzy rough set model based on granular ball computation, which enhances generalization ability, but it cannot handle high-dimensional fuzzy data with missing labels. In summary, existing fuzzy granular ball methods fail to uniformly address both internal and boundary fuzzy samples and lack sufficient attention to missing label samples, resulting in poor stability of the positive region. To this issue, a fuzzy granular ball rough set via deep reinforcement learning (DRL) is proposed, which enhances the ability to process fuzzy data by introducing Q-network to determine the class membership of fuzzy samples. In summary, existing granular ball rough sets face the following three major challenges in feature selection of high-dimensional fuzzy data. 1) The initialization of the granular ball is too random, failing to adequately measure the relationships between samples and label information, which may result in the loss of important samples and weaken feature selection perfor mance. 2) Although the fuzzy granular ball rough set exhibits strong adaptability to high-dimensional data, it overlooks fea ture preference during feature selection, leading to an incomplete reflection of the impact of features on data partitioning. 3) Although fuzzy granular balls enhance the ability to han dle fuzzy data, they do not provide a unified approach for processing both internal and boundary fuzzy samples, resulting in poor stability of the positive region. For high-dimensional fuzzy data classification, there have been adaptive feature selection methods based on fuzzy granular ball rough sets \[20\], \[21\], \[22\]. However, these methods over look the relationships between samples, leading to instability in performance. To this issue, a strategy for ball center selection via sample aggregation and spacing is proposed, and the Ma halanobis distance is improved, thereby forming a more stable fuzzy granular ball neighborhood. Sun et al.\[2\] proposed a fuzzy granular ball neighborhood rough set. However, it neglects sam ple label information, which reduces feature credibility. To this issue, a feature preference mechanism is introduced, defining the granular ball advantage degree of a sample regarding specific features. Currently, no fuzzy granular ball methods focusing on feature preference have been applied to high-dimensional data dimensionality reduction. Therefore, we design a fuzzy advantage granular ball rough set model for feature selection. To improve the handling of fuzzy samples with missing labels, we propose a DRL mechanism compatible with the granular ball structure, which accurately divides fuzzy samples into different regions. In addition, research via DRL with granular balls for high-dimensional data dimensionality reduction and feature se lection is still relatively scarce. In recent years, filtering feature selection based on granular balls has been widely applied in data mining. In this context, a filtering feature selection algorithm integrating DRL and granular ball rough sets is proposed for high-dimensional fuzzy continuous and numerical features. Our main contributions are summarized as follows. 1) To improve the stability and accuracy of the granular ball initialization and enhance its adaptability to sample distribution, the Mahalanobis distance is introduced to optimize the calculation of the granular ball radius, provid ing a more precise representation of the relative distances between samples. By mixing sample aggregation degree and spacing, a novel granular ball center is determined, ensuring that the granular ball center better represents the sample distribution. 2) To enhance the credibility of the granular ball to measure features, a feature preference mechanism is introduced, defining the advantage relationship between different fea tures and constructing the granular ball advantage degree. By mixing advantage degree with purity, the importance of features is comprehensively evaluated. In addition, based on advantage relationships, advantage neighborhood en tropy is defined, providing sequential guidance for feature traversal. 3) To strengthen the ability of the granular ball to handle fuzzy samples, a DRL mechanism is introduced, defin ing the sample state, actions, and reward criteria. By incorporating a smoothing strategy into the loss function, aggressive predictions are reduced, thereby enhancing the model’s accuracy in classifying fuzzy samples across different regions of the granular ball and improving its capability to handle fuzzy data. The rest of this article is organized as follows. Section II is the research background. Section III explains filter-based feature selection. Section IV presents classification experiments. Finally, Section V concludes this article.

II. RELATED WORK

A. Granular Ball Rough Sets

The granular ball is essentially a labeled dataset, with its label defined as the most frequent label in the dataset \[8\]. The purity of a granular ball is the ratio of the count of the dominant label to the total number of labels \[23\]. Let Ʋ be the dataset, and the granular ball gb is generated by partitioning Ʋ. The radius and center of the granular ball, denoted as gbc and gbr, can be defined \[2\] as

gbc =1/|gb|  |gb|

i=1 xi, gbr =1/|gb|  |gb|

i=1 ||xi − gbC || (1)

where xi represents the ith arbitrary sample in the granular ball gb, and |gb| denotes the number of samples in the granular ball.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 3 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1675

Fig. 1. Framework of the developed FGFSD model.

Let Ʋ be the dataset, and the granular ball gb is generated by partitioning Ʋ. The purity of the granular ball can be defined as

gblab P = |{xi ∈ gb|lab(xi)= lab(gb)}|/|gb| (2)

where lab is the label function of xi or gb, the label that appears most frequently in gb is referred to as the label of the granular ball gb. Let Ʋ = {x 1, x 2, ... , xn } be a nonempty finite set, from

which granular balls gbk (k = 1, 2, ... ,s) are generated. For xi  gbk , the granular ball neighborhood of xi is defined \[13\] as

gbσ(xi)= {x|∀x ∈ gbk, dis(xi, gbck) ≤ gbrk} (3)

where gbck is the kth ball center of, gbrk is the radius of the kth granular ball, and dis denotes the Euclidean distance. Let <Ʋ, FS, DS > be a decision system, where FS and DS are the condition and decision features, respectively, and the universe Ʋ/DS = {E 1, E 2, ... , Ep }. For any subset Ɓ  FS, the upper and lower approximations of an equivalence class Ez can be defined as

BNEz = {xi ∈ U|xi ∈ gbk(B), gbσ(xi) ∩ Ez =Ø} (4)

BNEz = {xi ∈ U|xi ∈ gbk(B), gbσ(xi) ⊆ Ez}. (5)

B. Reinforcement Learning

Reinforcement learning allows an agent to interact with the environment, update its state through rewards, and iteratively learn an optimal policy via Q-learning \[24\]. The Q-table is continuously updated during the algorithm iterations, with the update process following the principles of the Bellman equation, which is expressed \[24\] as:

π(st, ac)= argmax ac∈AC Q(st, ac). (6) The Q is the maximum cumulative reward obtained by taking action act in state stt at time t. The Q value is composed of the immediate reward and the expected return under the optimal policy; it can be expressed as

Qt+1(stt, act)

= Q(stt, act)+ α ×  rft + γ × max ac Q(stt+1, ac)

− Q(stt, act)  (7)

where α is the learning rate, α  {01}, rf is the immediate reward, and γ is the discount factor, γ  {01} \[25\].

III. PROPOSED METHOD

This article proposes a fuzzy advantage granular ball rough set feature selection method via DRL, as illustrated in Fig. 1. The method includes the following three main parts. 1) By adopting the method for determining the ball center via sample aggregation and spacing, the issue of insufficient sample representation during granular ball initialization is addressed. 2) By adopting the feature preference mechanism and a new hybrid feature measurement method, the issue of insufficient reliability in the decision-making system is addressed. 3) By adopting a DRL mechanism based on smoothing strate gies, the issue of fuzzy sample classification within the granular ball is addressed.

A. Granular Ball Radius

Xia et al. \[13\] emphasized that an appropriate ball radius en sures a suitable sample count, thereby enhancing measurement

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 4 -->

1676 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

effectiveness. Sun et al. \[2\] defined the ball radius via the stan dard deviation coefficient, enhancing the search capability of the granular ball in sample space. However, its label information was not effectively utilized. Therefore, a Mahalanobis-based metric incorporating class labels and a regularization term is introduced to robustly define the ball radius and alleviate high-dimensional bias \[26\]. Let GBFS = < Ʋ, FSDS, Ѵ, ϝ > is a fuzzy information decision system, Ʋ = {x 1, x 2, ... , xn } is a finite sample set,

and each sample xi is an h-dimensional feature vector, A˛ = {a 1, a 2, ... , ah } is the feature set, FS and DS are the condition and decision feature sets, respectively, and Ɓ  FS is a feature subset. The fuzzy ball gb is a subset induced from Ʋ, and Ѵ is the ordered finite value domain of a. ϝ is the relationship between x and a. For any xi  Ʋ, DS(xi ) is its decision value, and the decision feature set DS generates a partition of Ʋ as Ʋ/IND(DS)

= {E 1, E 2, ... , Ep }. Definition 1: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi , xj  gbk , the Mahalanobis distance between them can be defined as

gbdM(xi,xj )= xi − xjM

=  (xi − xj ) T (M − λI) −1 (xi − xj ) (8)

where xi and xj are two samples, M is the covariance matrix of the dataset, and λ (λ > 0) is the regularization coefficient. Then, the radius of the granular ball gbr can be defined as

gbr =1/|gbk| |  gbk|

i=1 gbdM(xi, gbc) (9)

where |gbk | is the samples number in ball and gbc is the ball center.

B. Ball Center via the Aggregation Degree and Spacing

Qian et al. \[19\] noted that granular ball uses k-means for random ball center initialization, which can be affected by noise and outliers. Zhu et al. \[27\] proposed a dynamic initialization method considering both density and clustering distance to mitigate noise sensitivity. Inspired by this, a method associating sample aggregation degree and spacing is designed to improve the stability of granular ball initialization. 1) Sample Aggregation Degree and Sample Spacing: To en sure the correct selection of distances between xi , a global weighted mean spacing (MeaGws) is introduced, since the dis tances between xi vary with the number of ball centers. Definition 2: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi  gbk , gbk  Ʋ, the global weighted

mean spacing (MeaGws) can be defined as

MeaGws = n i=1 max(gbdM(xi)) + min(gbdM(xi)) (n − s) × s × 2 (10)

where n is the total number of samples in Ʋ, and s is the number of granular balls. Remark 1: The intersample spacing in Ʋ varies with the number of fuzzy ballss, while the global weighted mean spacing effectively quantifies their distances. To capture the correlation among samples, the local aggrega tion degree is defined as the number of samples contained within a neighborhood centered at xi , with a radius of MeaGws and a control coefficient nc. Definition 3: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi , xj  Ʋ, the local aggregation degree of

xi can be defined as

gbρ(xi)= 1 n n

i=1,i=j λ  MeaGws − gbdM(xi,xj ) 2(nc) 2  (11)

λ(value)= 1, if value ≥ 0 0, otherwise (12)

where |gbk | represents the total number of samples in the gran ular ball, nc is the neighborhood control factor in the supplied Supplementary File \[27\], and λ() is an indicator function with a value of either 0 or 1. Remark 2: gbρ (xi ) characterizes the local aggregation str ength of a sample by counting the number of effective neighbor ing samples within an adaptive radius MeaGws. It serves as a distance-threshold-based local density estimate for identifying samples located in high-density regions, thereby providing a reliable basis for stable granular ball center initialization. To overcome the ambiguity in defining representative dis tances during granular ball center generation, the sample spacing between xi and xj is defined based on their local aggregation re lationship, thereby achieving an adaptive and aggregation-aware measurement of intersample distance. Definition 4: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi , xj  Ʋ. Then, the sample spacing gbδ (xi ) of xi can be defined as

gbδ(xi)= { min xj :gbρ(xj )>gbρ(xi) gbdM(xi,xj ),

if ∃xj with gbρ(xj ) > gbρ(xi) max xj =xi gbdM(xi,xj ), otherwise

(13)

where xi is the sample with the highest local aggregation degree in the gbk , and xj is the sample farthest from xi within gb. Remark 3: gbδ (xi ) is used to suppress redundant centers within the same high-density region. When higher aggregation points exist nearby, redundancy is identified by spatial separa tion; when a sample itself is highly aggregated, its represen tativeness as a center is evaluated by its coverage capability, thereby preventing repeated center selection. 2) Determination of the Initial Granular Ball: To de scribe the global distribution of sample aggregation and spac ing, the local aggregation degree and sample spacing of each sample are computed, which serves as a unified and quantifiable reference for determining granular ball centers. Definition 5: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, xi  gbk ,. Then, the mean aggregation degree (MeaAgg) and mean spacing (MeaSpa) for all samples can be defined as

MeaAgg = 1 n n

i=1 gbρ(xi), MeaSpa = 1 n n

i=1 gbδ(xi). (14)

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 5 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1677

Fig. 2. Fuzzy sample recognition strategy based on DQN.

Remark 4: Based on the definitions of MeaAgg and MeaSpa, three sets are constructed to determine the initial ball centers: gbA (samples with local aggregation degree > MeaAgg), gbB (samples with spacing > MeaSpa), and gbcO (the final set of initial fuzzy granular ball centers). Specifically, the process of generating the initial granular ball center set follows the steps outlined in the following. 1) First, calculate the mean sample aggregation degree MeaAgg and mean sample spacing MeaSpa of the target sample set Ʋ using (14). 2) Then, filter the samples based on the aggregation degree criterion and the sample spacing criterion: if gbρ (xi ) > MeaAgg, add xi to set gbA; if gbδ (xj ) > MeaSpa, add xj to set gbB. 3) Finally, determine the candidate ball center set gbC: if |gbAgbB|≤2n 1/2, set AB = |gbAgbB| and gbC

= gbAgbB; if |gbAgbB| >2n 1/2, perform mul tistage filtering. a) Calculate the composite indicator gbρ (xi ) × gbδ (xi ) for each sample xi in gbAgbB. b) Sort by the composite indicator in descending order and select the top 2 samples, set AB = 2. c) Add the selected samples to the initial ball center set gbC. This can induce the generation of a granular ball center gbc, which is expressed as

gbc = |  gbC|

e=1 gbce. (15)

Example 1: Input: Assume that there are four sample points in a 5-D space: x 1 = \[0.7584, 0.4520, 0.0652, 0.7391, 0.1193\] T , x 2 = \[0.6228, 0.5133, 0.2132, 0.3969, 0.4216\] T , x 3 = \[0.9896, 0.9173, 0.6152, 0.8678, 0.2906\] T , and x 4 = \[0.1746, 0.5109, 0.7389, 0.3961, 0.7371\] T . Output: The gbr and gbc. The specific calculation steps are illustrated in Section A of the Supplementary Material provided. C. Deep Reinforcement Learning

Ji et al. \[22\] noted that granular balls near class boundaries often contain samples from multiple categories. However, un labeled samples are usually ignored during partitioning, de spite their importance in preserving boundary information. Liu et al. \[31\] introduced a reinforcement learning via granular ball method that enhances stability by clustering similar samples without requiring extensive labeled data. Inspired by this, we use DRL to identify fuzzy samples in the boundary regions and transform the selection problem into a Markov decision process (MDP) to optimize the strategy. To address the discrimination problem of fuzzy samples within granular balls, the process is formalized as MDP (see Fig. 2). In MDP, the state space is the fuzzy sam ple states, the action space corresponds to whether a sam ple is selected or not, and the reward function assigns re wards according to each sample’s contribution to feature selection. 1) State space: The state space represents the selection status of a single fuzzy sample. For a sample xi , its initial state is st = 0(unselected), and it is updated to 1 once the agent performs the selection operation. After traversal, the state set ST = {st 1, st 2, ... , stnu } records the final determination results of all samples. 2) Action space: The action space defines the decision for the current sample, where ac  {01}. Here, ac = 0 indicates “not selecting,” and ac = 1 indicates “selecting” the sample into the granular ball. After executing an action, the agent proceeds to the next sample and repeats the discrimination process. 3) Reward function: The reward function evaluates the impact of the current sample decision on the purity of the granular ball. The reward rf(xi ) is computed as the accuracy difference before and after the inclusion of the sample \[see (30)\], where t is time

rft = −\[Acc(stt) − Acc(stt−1)\]. (16) Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 6 -->

1678 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

A positive reward indicates that the selected sample en hances the granular ball purity, while a negative reward pe nalizes noisy or misleading samples. Through traversal and reward-driven updates, the agent learns a policy that maxi mizes the expected return Q(st, ac), thereby achieving adaptive fuzzy-sample discrimination and improving granular ball purity accuracy. In high-dimensional spaces, granular balls often suffer from inaccurate partitioning due to limited adaptability \[30\]. Liu et al. \[31\] proposed a granular ball RL method via Q-value updating, but it overrelies on the current maximum value, neglecting poten tially useful state–action pairs. To address this, we incorporate cross-entropy with label smoothing to mitigate overconfident predictions, enhance label discrimination, and apply L2 reg ularization to constrain model parameters, thereby improving accuracy in handling fuzzy samples. To reduce overreliance on a single class, a smoothing factor ε is applied to soften true label distribution, improving model generalization and robustness to fuzzy samples. Definition 6: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, then label-smoothed cross-entropy loss can be defined as

CE(y, yˆ)= − 

c  (1 − )yc log(ˆyc)+  c 

c yˆc  (17)

where ϵ  \[0.1, 0.2\] is the label smoothing parameter \[24\], C is the number of classes, yˆc is the model’s output probability for class c, and yc is the true label distribution for class c. To integrate DRL into fuzzy sample discrimination, a com posite loss function is designed. It minimizes the temporal difference error via Q-value regression, improves classification robustness through label-smoothed cross-entropy, and prevents overfitting with L2 regularization, thereby enhancing both accu racy and model stability. Definition 7: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, then the loss function can be defined as

L(θ)= E(st,ac,rf,st ,y)∼D\[(Qθ(st, ac)

− (rf + γmaxaQˆθ(st , ac )))2

+ λ · CE(y, yˆ)\] + μ · Reg(θ) (18)

where Qθ (st, ac) and Qθ (st , ac ) are the current and target Q-values, rf is the reward, γ = 0.9 is the discount factor, CE(y, yˆ) is the cross-entropy loss, λ = 0.01 balances the losses, and μ = 0.02 controls regularization \[14\]. The objective of L2 regularization is to prevent overfitting by adding a penalty term related to the model weights. The formula for the L2 regularization term can be expressed as

Reg(θ)= n

i θ2 i (19)

where θ is the model’s weight parameters, with θ = 0.2, and θi is the ith weight in the model \[24\]. To determine whether a boundary-fuzzy sample xi belongs to gbk , the trained Q-network evaluates the state and action pairs (st, ac). The final assignment can be defined as

ac∗ = arg max Q(st, ac) (20)

Ω(x, gb)= 1, if Q(st, 1) ≥ Q(st, 0) 0, otherwise (21)

where ac denotes the selection decision, and ac  {01}. Remark 5: Q(st, 1) and Q(st, 0) estimate the values of assigning or rejecting a sample to the granular ball, and Ω(xi

, gbk ) gives the final decision (1 = belongs, 0 = not).

C. Fuzzy Advantage Granular Ball Rough Sets

Sun et al. \[2\] noted that traditional fuzzy granular ball rough set focuses on the separability of feature values but overlooks the preference of features. However, in high-dimensional fuzzy datasets, the order of feature measurement is crucial. The domi nance rough set via dominance relation theory replaces the indis tinguishability relation, making it more suitable for information systems to partial and continuous features. Inspired by this, a fuzzy advantage granular ball rough set model is proposed. To capture relative feature-level advantages between samples, the preference differences across features are quantified to define the advantage function of xi with respect to xj , which forms the basis for constructing advantage relation (AR). Definition 8: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi , xj  gbk , Ɓ  FS. The degree of advantage of xi over xj under feature a is defined as

DdeB ij (xi,xj )

=  1 2  f(xi,a)−f(xj ,a) |f(xi,a)−f(xj ,a)| +1  , if fB(xi,a) = fB(xj ,a) 1, otherwise (22)

where f(xi , a) is the value of feature a on sample xi , and fB (xi , a) is the value of feature a for sample xi under the feature subset Ɓ. When a  Ɓ, fB (xi , a) is equivalent to f(xi , a), and the subscript Ɓ is used to emphasize that the feature value is evaluated within the current feature subset. To further characterize intersample advantage relationships, the feature AR is defined using the feature adv-antage degree, identifying the advantage between samples under each feature and forming the internal advantage structure of the fuzzy gran ular ball. Definition 9: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi , xj  gbk , gbk  Ʋ, and Ɓ  FS, with

a  Ɓ. The AR with respect to feature a is defined as

gb≥ B = {(xi,xj ) ∈ gbk × gbk|∀al ∈ B, DdeB ij ≥ η} (23)

where η  \[0, 1\] controls the AR in the supplied Supplementary File \[2\]. The advantage relation induces the advantage set correspond ing to xi as

\[gbk(xi)\]≥ B = {xj ∈ gbk|(xi,xj ) ∈ gb≥ B} (24)

where \[gb(xi)\]≤ Brepresents the set of objects in gbk that better xi . Definition 10: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi  gbk , gbk  Ʋ, Ɓ  FS, a  Ɓ, and

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 7 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1679

E  Ʋ/IND(DS). The upper and lower approximation sets of granular balls induced by the feature subset Ɓ on E are defined as

GBU B (E)= {xi ∈ gbk(B)|\[gbk(xi)\]≥ B ⊆ E} (25)

GBU B (E)= {xi ∈ gbk(B)|\[gbk(xi)\]≥ B ∩ E = ∅}. (26)

For xi  gbk, gbk  Ʋ, Ɓ  FS, a  Ɓ, and E  Ʋ/IND(DS). The approximation accuracy and approximation roughness of Ʋ with respect to Ɓ can be defined as

gbU γ (gb≥ B,E)= |GBU B (E)| |GBU B (E)| = |GBU B (E)| |U|−|GBU B (E)| (27)

gbU σ (gb≥ B,E)=1 − gbU γ (gb≥ B,E). (28)

To depict the information distribution of feature subsets in fuzzy environments, the fuzzy advantage neighborhood entropy is defined by quantifying neighborhood information. Definition 11: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi  gbk , gbk  Ʋ, Ɓ  FS, and a  Ɓ. Let gbk is the neighborhood class with respect to Ɓ. The fuzzy advantage neighborhood entropy of Ɓ is defined as

F GBH(E|B)= − p

t=1 log2(1 + gbU σ (Et))

- 

|U|

i=1  |gbk ∩ \[gbk(xi)\]≥ B| |U|  log2  |gbk ∩ \[gbk(xi)\]≥ B| |gbk|  . (29)

Property 1: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi  gbk , gbk  Ʋ, Ɓ  FS, and a  Ɓ. Let xi ’s neighborhood class with respect to Ɓ be gbk , and let Ʋ/IND(DS) = {E 1, E 2, ... , Ep }. 1) If and only if for xi  Ʋ, gbk (xi ) = Ʋ, and Ez  Ʋ/DS,

when |Ez | = 1, FGBH(E|Ɓ) reaches its peak value of |Ʋ|log2(|Ʋ|). 2) If and only if all xi are elements in the positive domain, FGBH(E|Ɓ) reaches its least value of 0. Property 2: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for any two subsets P  FS and G  FS, if G  P, then

F GBH(E|P) ≤ F GBH(E|G). (30)

The proof processes for Properties 1 and 2 are provided in the Supplementary Material. Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for Ɓ  FS, if and only if 1) FGBH(E|Ɓ) = FGBH(E|FS); 2) For a  Ɓ, FGBH(E|Ɓ-{a}) > FGBH(E|FS), then Ɓ is

called a reduction of FS with respect to E. Definition 12: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, forƁFS, then the internal feature importance of a  FS-Ɓ with respect to E can be defined as

gbSig(a, B, E)= F GBH(E|B) − F GBH(E|B ∪{a}). (31)

Remark 6: Definition 12 provides a theoretical characteriza tion of feature reduction, where the equality condition serves only as a conceptual criterion for preserving discriminative capability. In the actual algorithm, feature selection is guided by the relative variation of evaluation functions, thereby avoiding reliance on strict equality in continuous-data scenarios.

D. Granular Ball Advantage Degree

Chen et al. \[7\] noted that the traditional granular ball purity, defined as the proportion of dominant-class samples, fails to capture feature preference in high-dimensional fuzzy data and thus cannot fully reflect feature effects on data partitioning. Dominance relation theory addresses inconsistencies arising from preference features and identifies redundant information among features \[29\]. Inspired by this, a granular advantage degree measure via dominant relation theory is designed. To address the limitation of traditional granular ball purity that overlooks feature preference, an AR based on granular ball advantage measure is introduced to better capture feature contributions and enhance discrimination in high-dimensional fuzzy data. Definition 13: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for xi  gbk , gbk  Ʋ, then the advantage degree of gbk can be defined as

gbdom p = |gbsup k | |gbk| , gbsup k =\[gb(xi)\]≥ B, gbinf k =gbk−\[gb(xi)\]≥ B. (32)

Chen et al. \[7\] enhanced the robustness of granular ball rough sets using fuzzy membership, but their approach relies on a single purity measure, limiting its ability to remove redundant features. Sun et al. \[30\] introduced a hybrid criterion to improve high-dimensional classification accuracy. Inspired by this, we combine feature preference with label consistency to construct a hybrid index of advantage degree and purity, enhancing the reliability and discriminative power of feature evaluation. Definition 14: Let GBFS = < Ʋ, FSDS, V, F > be a decision system, for gbk Ʋ,ƁFS, and aƁ, then the hybrid

measure gbmix p of gb with respect to B for a can be defined as

gbdom p (B, a)= gbdom p (gbsup k (B)) − gbdom p (gbsup k (B −{a})) (33)

gblab p (B, a)= gblab p (gbsup k (B)) − gblab p (gbsup k (B −{a})) (34)

gbmix p (B, a)= 1, if gbdom p (B, a) ≥ 0 and gblab p (B, a) ≥ 0 0, if gbdom p (B, a) < 0 or gblab p (B, a) < 0. (35)

Remark 7: When the value of gbmix p is 1, it indicates that feature a is more important to the condition feature subset B. 1) Algorithm Design: The construction of the fuzzy advan tage granular ball rough set feature selection algorithm (FGFSD) Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 8 -->

1680 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

Fig. 3. FGFSD algorithm overall flowchart.

model is as follows. First, the ball radius is defined via the Mahalanobis distance, and the ball center is determined by associating sample spacing and aggregation degree. Then, the upper and lower approximation sets of fuzzy advantage granular balls are defined, with feature importance evaluated through fuzzy advantage neighborhood entropy. Next, a mixed feature measure is designed by bonding granular advantage and purity. Finally, a DRL loss function is defined to handle fuzzy sam ples by incorporating label smoothing strategy constraints. The FGFSD algorithm is described in Algorithm 1. Furthermore, the algorithm flowchart of FGFSD is shown in Fig. 3. The source code for the experiments is available online.1 The computational complexity of the FGFSD is summarized as follows. In the initialization stage (Steps 1–3), scanning all samples and preparing the Q-network and replay memory requires O(n). During DQN training (Steps 4–17), the agent processes nf fuzzy samples over nt training steps, and each step involves action selection and a forward–backward pass dominated by the action-space size sp and network scale ns,

yielding O(nf × nt + (sp + ns)). The subsequent computation of granular ball statistics and neighborhood measures (Steps 18–23) costs O(s × h 2), followed by feature scoring and sorting (Steps 24–27) with O(s × h + hlogh). Final feature selection and granular ball refinement (Steps 28–30) require O(s final). Therefore, the overall complexity is O(n + nf × nt +(sp + ns) + s × h 2 + hlogh + s final), where n is the number of samples, h is the number of features, s is the number of granular balls,

s final is the number of final granular balls, nf is the number of fuzzy samples, nt is the number of training steps per round, sp is the action space size, and ns is the network scale. Since O(nf × nt), O(hlogh), and O(s final) are significantly smaller compared to O(s × h 2), they can be regarded as con stants. Therefore, the worst-case computational complexity of FGFSD is approximately O(s × h 2). Table I provides a detailed comparison of the computational complexity of FGFSD with other competitive algorithms. To enhance the comprehensibility of the proposed method, we provide a worked example of a decision system. Example 2: Given a decision system <Ʋ, FS{D}>, this work evaluates feature contributions via granular ball condi tional entropy and advantage degree to output a reduct feature subset that preserves discriminative capability. A concrete illus trative example is provided in the Supplementary Material. As shown in Table I, the computational complexity of FGFSD is slightly better than that of FNGCE, TFSFB, FNIB, BIBE,

1\[Online\]. Available: https://github.com/lianghb11/FGFSD Algorithm 1: FGFSD.

TSFNFR, GBFRD, and GBFSO. It is comparable to SPESI, FN-VPGBR, and FGBRS, but weaker than PNMIPSI, GBFSL, and FGBERS.

IV. EXPERIMENTS AND ANALYSIS

A. Experimental Design

To evaluate the effectiveness of FGFSD, 20 datasets were used, including ten high-dimensional small-sample datasets and

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 9 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1681

TABLE I COMPARISON OF COMPUTATIONAL COMPLEXITY

TABLE II CHARACTERIZATION OF 20 DATASETS

ten low-dimensional large-sample datasets. These datasets2 are widely used in biological and genetic feature selection and cover diverse sample sizes and feature characteristics. This diversity enables a comprehensive assessment of the algorithm’s rational ity and generalization. A summary of the datasets is provided in Table II. To assess the algorithm’s robustness under noise and label missing conditions, 10% noisy samples were injected into the datasets in Table II by randomly selecting 10% of the samples and swapping their labels across different classes, while an additional 10% of nonnoisy samples were fuzzified to simulate missing labels. Experiments were conducted on a Windows 11 platform (16 GB RAM, i7-13700) using the k-nearest neighbors (KNN, k = 10) and support vector machine (SVM) classifiers. The evaluation metrics include mean accuracy (ma), feature count (fn), mean precision (mp), and F1 score, where “↑” and “↓” denote that higher or lower values are preferable. The best results are shown in bold and underlined, and the last row reports the average performance. “±” is the standard deviation of classification accuracy under tenfold cross-validation, where a larger value indicates greater variability in the results. All variables used in this article are summarized in Table II in the Supplementary Material. To verify the superiority of FGFSD, this article compares it with other granular ball feature selection (GBFS) algo rithms and conventional feature selection (CFS) algorithms.

2\[Online\]. Available: http://www.gems-system.org, http://featureselection. asu.edu/datasets.php, and http://archive.ics.uci.edu/ml/index.php The seven GBFS algorithms include FN-VPGBR \[7\], GBFRD \[33\], FGBRS \[34\], GBFSL \[35\], FCPFS \[36\], FGBERS \[22\], and GBFSO \[2\]. The seven CFS algorithms include FNGCE \[37\], TFSFB \[38\], SPESI \[39\], FNIB \[40\], BIBE \[41\], TSFNFR \[42\], and PNMIPSI \[33\]. A brief overview of these algo rithms has been provided in Table I of the Supplementary Material.

B. Experimental Results Under the KNN and SVM Classifier

To evaluate the classification performance of FGFSD on high-dimensional data, experiments were conducted using the KNN and SVM classifiers. This section reports the average classification results of 15 comparative methods on ten high dimensional datasets and ten low-dimensional datasets based on tenfold cross-validation. The comparisons with the seven GBFS algorithms are presented in Tables III–V and Tables III–V in the supplied Supplementary Material, while the comparisons with the seven CFS algorithms are shown in Tables VI–XI in the supplied Supplementary Material. A synthetical analysis of Tables III and III, VI, and IX in the supplied Supplementary Material shows that although some comparative methods achieve high classification accuracy on certain datasets, their standard deviations are generally large, mostly ranging from 0.05 to 0.10, indicating sensitivity to data partitioning and classifier variations. In contrast, FGFSD con sistently maintains smaller standard deviations under both KNN and SVM classifiers, with most datasets falling within the range of 0.03–0.05 and the smallest overall fluctuation in terms of the mean. In ma, FGFSD performs best on 13 datasets, and although it is slightly inferior to FGBERS on the horse dataset, its mean

ma across ten datasets is higher than that of FGBERS, while also outperforming FGBERS in the other three metrics. This shows that the performance of FGFSD is stable and reproducible, and that the selected feature subsets exhibit strong robustness across different datasets and classification scenarios. As shown in Table IV, FGFSD outperforms GBFSL, GBFSO, and FCPFS in the fn, mp, and F1 metrics across ten low dimensional large-sample datasets. For F1, although FGFSD is slightly worse than FN-VPGBR on the Wdbc and Anneal, it achieves the best performance on eight datasets. According to Table III, FGFSD outperforms the GBFSL, FCPFS, and GBFSO algorithms in four metrics on ten high-dimensional small-sample datasets, consistently leading in the average per formance compared to all GBFS algorithms. In mp, FGFSD ranks second with a slight disadvantage of 0.013, 0.0043, 0.0125, and 0.01 in WrapAR10P, Lung Cancer, ALL AML, and Brain Tumor1 datasets, respectively, but it performs best in the remain ing datasets. For F1, although FGFSD does not achieve the best performance in some datasets, its overall mean still surpasses that of other algorithms. The failure to achieve optimal results in some metrics may be due to the neglect of boundary features between categories in the samples. However, compared to other GBFS algorithms, FGFSD still performs better overall. On 20 datasets, FGFSD consistently achieves superior per formance over 14 representative feature selection methods. As shown in Tables IV and V in the supplied Supplementary Ma terial, FGFSD outperforms TFSFB and BIBE in all metrics in ten low-dimensional small-sample datasets, with mean values Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 10 -->

1682 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

TABLE III EXPERIMENTAL RESULTS OF EIGHT GBFS ALGORITHMS ON 20 DATASETS BASED ON THE KNN CLASSIFIER (MA±STD)

TABLE IV EXPERIMENTAL RESULTS OF EIGHT GBFS ALGORITHMS ON TEN HIGH-DIMENSIONAL DATASETS BASED ON THE KNN CLASSIFIER

surpassing all CFS. For F1, FGFSD attains the best results on most datasets, except Heart2, Anneal, and Waveform. In high dimensional evaluations, FGFSD exceeds TFSFB, FNIB, and PNMIPSI on four metrics. On WrapAR10P, it trails TSFNFR by just 0.003 in mp, yet maintains overall superiority. Slight declines on Leukemia 1 and 2 are attributed to the granular ball division mechanism, which may discard boundary samples and lose informative features. Overall, FGFSD achieves remark able classification accuracy and stability across both high- and low-dimensional datasets, confirming its capability in removing redundant features. Across all three experimental evaluations (see Tables VII, VIII, X, and XI in the supplied Supplementary Material), FGFSD consistently demonstrates superior overall performance on ten datasets under three metrics. For high-dimensional datasets, FGFSD in Table VIII in the supplied Supplementary Material ranks first on seven datasets, with its mean ma about 0.0411 higher than GBFERS, and achieves significantly lower 8.6 and 3.6 reductions in fn on Leukemia 3 and Lung Cancer, respectively. In low-dimensional datasets, it in Table VIII in the supplied Supplementary Material attains top ma and F1 on eight and seven datasets, respectively, while maintaining compact feature subsets with notably smaller in fn on Wdbc, Credit, and German. Similarly, results in Tables X and XI in the supplied Supplementary Material confirm FGFSD’s consistent advantage, achieving the best or second-best results on over

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 11 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1683

TABLE V EXPERIMENTAL RESULTS OF EIGHT GBFS ALGORITHMS ON TEN LOW-DIMENSIONAL DATASETS BASED ON THE KNN CLASSIFIER

70% of datasets, with only minor deviations on Heart1 and Brain Tumor 1. Overall, FGFSD effectively balances feature compactness and classification accuracy, showing strong ro bustness, stability, and generalization across both high- and low-dimensional feature selection tasks.

C. Performance of FGFSD in Terms of Feature Selection Rate (FSR) and Classification Error Rate (CER)

To highlight the advantages of FGFSD in terms of FSR and CER, Fig. 3 presents a comparative analysis of FGFSD and seven GBFS-based algorithms in 20 datasets. As shown in Fig. 4, the FSR and CER are the results of all methods exe cuted 20 times. Compared to the other seven methods, FGFSD performs superiorly across 20 datasets, especially in the FSR and CER metrics. On low-dimensional datasets (Heart1, Wdbc, and Waveform), FGFSD performs similarly to SPESI, but on the Wine and Anneal datasets, FGFSD and SPESI outperform the other six algorithms in terms of classification performance. In contrast, FGFSD shows more significant advantages on ten high-dimensional datasets, indicating that FGFSD can more effectively identify the optimal feature subset with a low CER and fewer features in large-scale data processing, outperforming the other seven algorithms.

D. Performance of FGFSD on High-Dimensional Dataset

To more intuitively demonstrate the advantages of FGFSD, a radar chart in Fig. 5 is presented. The red solid line is the FGFSD algorithm. Except for the fn (where smaller values are better), the higher the value of other metrics, the better. In Fig. 5(b), the red solid line covers the smallest area, indicating that FGFSD selects the fewest features. In Fig. 5(a)–(d), the red solid line covers most of the outer points, indicating that FGFSD significantly outperforms other algorithms in terms of ma, mp, and F1 on ten high-dimensional datasets.

F. Parameter Sensitivity Analysis

To analyze the impact of parameters on FGFSD performance, we conducted a parameter sensitivity experiment. Fig. 6 shows the results of the experiment on four high-dimensional fuzzy datasets: Yale, WrapAR10P, Lung Cancer, and ALL AML, illustrating the influence of the granular ball purity thresh old (pt) and fuzzy sample ratio (fr). The results indicate that pt has a significant effect on average classification accuracy. When pt is close to 8, the algorithm’s accuracy improves, suggesting that overly strict purity constraints are detrimen tal to feature selection. Similarly, when fr is around 2, the model performs best, indicating a negative correlation between the fuzzy sample ratio and classification performance. Proper handling of fuzzy samples is crucial for granular ball feature measurement.

G. Statistical Analysis

To evaluate the statistical effectiveness of the comparison methods, the average rankings and Friedman test results of the 15 algorithms on the ten high-dimensional datasets are reported in Tables XIII and XIV in the Supplementary Material, with

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 12 -->

1684 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

Fig. 4. CER and FSR acquired by eight compared methodologies for 20 datasets. (a) Hepatitis. (b) Wine. (c) Heart 1. (d) Heart 2. (e) Horse. (f) Wdbc. (g) Credit. (h) Anneal. (i) German. (j) Waveform. (k) Yale. (l) WrapAR10P. (m) Lung Cancer. (n) ALL AML. (o) Leukemia 1. (p) Leukemia 2. (q) Leukemia 3. (r) Brain Tumor 1. (s) Brain Tumor 2. (t) Prostate.

Fig. 5. Radar charts under four indicators. (a) ma. (b) fn. (c) mp. (d) F1.

Fig. 6. Radar charts under four indicators diversity of measurement strategies still call for improvements in computational efficiency. (a) Yale. (b) WrapAR10P. (c) Lung Cancer. (d) ALL AML.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 13 -->

LIANG et al.: FUZZY ADVANTAGE GRANULAR BALL ROUGH SET FOR FEATURE SELECTION VIA DEEP REINFORCEMENT LEARNING 1685

Fig. 7. Nemenyi test of 14 methods under the KNN classifier. (a) gb-ma. (b) gb-fn. (c) fs-ma. (d) fs-fn.

α = 0.1, Dn = 1, An = 8, and a critical difference CD = 2.6937

### \[30\]. As shown, FGFSD achieves FF values exceeding 2.6937

### on all metrics, indicating superior performance over the other 14

### algorithms under the KNN. To further illustrate the differences

among the competing methods in Tables III–V, a CD plot \[10\] is adopted in Fig. 7, where algorithms connected by a line ex

### hibit no significant difference and the leftmost position denotes

### the best method. This result shows that GBFSO demonstrates

### statistically better classification performance than the remaining

### algorithms.

### H. Discussion

### The comprehensive analysis of the above experiments leads

### to the following conclusions.

1) TablesIII–V of this article and Tables III–V in the supplied

### Supplementary Material show that FGFSD achieves op

### timal classification on most datasets. The results indicate

### that FGFSD significantly enhances the ability to handle

### fuzzy data in feature selection compared to other algo

rithms. This is due to its use of an improved DRL, which

### efficiently reduces the interference of fuzzy samples in the

### data.

2) As presented in Tables VI–XI in the Supplementary Mate

### rial, FGFSD performs strongly across all four metrics and

### effectively suppresses noise interference. However, its ma,

fn, and mp values are slightly inferior to those of BIBE

and TSFNFR in CFS. This may stem from a suboptimal

### fuzzy-sample judgment strategy in the early DRL phase,

### resulting in reduced performance on the WrapAR10P and

### ALL AML datasets.

V. CONCLUSION

### This article proposes a FGFSD that integrates DRL and

### AR strategies. First, FGFSD refines ball radius computation

### using the Mahalanobis distance, defines sample aggregation

### and spacing, and determines ball center positions to construct

### granular ball neighborhoods. Second, an advantage degree is

### established via feature credibility, and feature importance is

### evaluated jointly with purity. Third, by incorporating DRL,

### the algorithm accurately identifies the category affiliation of

### fuzzy samples, improving its handling of fuzzy data. Finally,

### FGFSD selects an optimal feature subset from the candidate

### set, and experimental results demonstrate strong classification

### performance. However, several limitations remain.

### 1) FGFSD depends heavily on early-stage model training,

### which may cause category misclassification.

### 2) FGFSD overlooks feature interactions, potentially omit

### ting low-importance but informative features, and may

### perform poorly on datasets with imbalanced feature

### distributions.

### Future work will focus on developing stable and granular ball

### partition strategies and investigating learning strategies to reduce

### the impact of sample space sparsity on partitioning.

REFERENCES

\[1\] B. B. Sang, L. Yang, W. H. Xu, H. M. Chen, T. R. Li, and W. T. Li, “Multi-scale information fusion to feature selection using fuzzy rough combination entropy,” Inf. Fusion, vol. 117, 2025, Art. no. 102901. \[2\] L. Sun, H. Liang, W. Ding, and J. Xu, “Granular ball fuzzy neigh borhood rough sets-based feature selection via multi-objective mayfly optimization,” IEEE Trans. Fuzzy Syst., vol. 32, no. 11, pp. 6112–6124, Nov. 2024. \[3\] W. Ding, C.-T. Lin, and W. Pedrycz, “Multiple relevant feature ensemble selection based on multilayer co-evolutionary consensus MapReduce,” IEEE Trans. Cybern., vol. 50, no. 2, pp. 425–439, Feb. 2020. \[4\] W. P. Ding, H. C. Yao, J. S. Huang, T. Hou, and Y. Geng, “Evolutionary multistage multitasking method for feature selection in imbalanced data,” Swarm Evol. Comput., vol. 91, 2025, Art. no. 101821. \[5\] Y. H. Li, X. K. Wang, X. Yang, W. F. Gao, W. P. Ding, and T. R. Li, “Fusion enhanced multi-label feature selection with sparse supplementation,” Inf. Fusion, vol. 117, 2025, Art. no. 102813. \[6\] J. Xie, W. Kong, S. Xia, G. Wang, and X. Gao, “An efficient spectral clustering algorithm based on granular-ball,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 9, pp. 9743–9753, Sep. 2023. \[7\] Y. X. Chen, Z. H. Huang, and J. J. Li, “Fuzzy neighborhood based variable precision granular-ball rough sets with applications to feature selection,” Fuzzy Sets Syst., vol. 512, no. 15, 2025, Art. no. 109382. \[8\] S. Xia, B. Shi, Y. Wang, J. Xie, G. Wang, and X. Gao, “Efficient and adap tive clustering via granular-ball computing for complex data,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 7, pp. 12159–12172, Jul. 2025, doi: 10.1109/TNNLS.2024.3497174. \[9\] S. T. Cheng, X. Y. Su, B. Y. Chen, and H. M. Chen, “A granular-ball mean shift outlier detector,” Pattern Recognit., vol. 159, 2025, Art. no. 111115. \[10\] D. D. Cheng, C. Zhang, and Y. Li, “A fast granular-ball based DBSCAN clustering algorithm,” Inf. Sci., vol. 674, 2024, Art. no. 120731. \[11\] X. Cao, X. Yang, S. Xia, G. Wang, and T. Li, “Open continual feature selection via granular-ball knowledge transfer,” IEEE Trans. Knowl. Data Eng., vol. 36, no. 12, pp. 8967–8980, Dec. 2024. \[12\] L. J. Zhang, G. P. Lin, L. Wei, S. J. Liao, and Y. D. Lin, “A novel ANN based feature subset selection in multi-scale granular ball neighborhood decision tables,” Neural Netw., vol. 185, 2025, Art. no. 107178. \[13\] S. Xia et al., “A unified granular-ball learning model of Pawlak rough set and neighborhood rough set,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 1, pp. 1719–1733, Jan. 2025. \[14\] J. Yang, Z. Z. Liu, S. Y. Xia, G. Y. Wang, Q. H. Zhang, and S. A. Li, “A novel three-way classifier with granular-ball neighbor hood rough sets based on uncertainty,” vol. 32, no. 8, pp. 4376–4387, 2024. \[15\] J. J. Zhang, K. Sun, B. Huang, T. X. Wang, and X. Wang, “Attribute reduction based on a rapid variable granular ball generation model,” Expert Syst. Appl., vol. 265, 2025, Art. no. 126030. \[16\] S. Y. Xia, X. Y. Lian, G. Y. Wang, X. B. Gao, Q. H. Hu, and Y. B. Shao, “Granular-ball fuzzy set and its implement in SVM,” IEEE Trans. Knowl. Data Eng., vol. 36, no. 11, pp. 6293–6304, 2024. \[17\] C. Gao, X. Tan, J. Zhou, W. Ding, and W. Pedrycz, “Fuzzy gran ule density-based outlier detection with multi-scale granular balls,” IEEE Trans. Knowl. Data Eng., vol. 37, no. 3, pp. 1182–1197, Mar. 2025. \[18\] Y. H. Sun and P. Zhu, “Online group streaming feature selection based on fuzzy neighborhood granular ball rough sets,” Expert Syst. Appl., vol. 249, 2024, Art. no. 123778. \[19\] W. B. Qian, F. K. Xu, and J. T. Huang, “A novel granular ball computing based fuzzy rough set for feature selection in label distribution learning,” Knowl.-Based Syst., vol. 278, no. 25, 2023, Art. no. 110898.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 14 -->

1686 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 5, MAY 2026

\[20\] D. Xia, G. Wang, Q. Zhang, J. Yang, and S. Xia, “Three-way approxima tions fusion with granular-ball computing to guide multigranularity fuzzy entropy for feature selection,” IEEE Trans. Fuzzy Syst., vol. 32, no. 10, pp. 5963–5977, Oct. 2024. \[21\] H. G. Ju, J. R. Li, and W. P. Ding, “Class-specific semi-supervised feature selection with fuzzy convex balling information granularity,” Inf. Sci., vol. 700, 2025, Art. no. 121821. \[22\] X. Ji, J. H. Peng, P. Zhao, and S. Yao, “Extended rough sets model based on fuzzy granular ball and its attribute reduction,” Inf. Sci., vol. 640, 2023, Art. no. 119071. \[23\] W. H. Shu, J. H. Yu, T. Chen, and W. B. Qian, “Neighbourhood dis cernibility degree-based semi-supervised feature selection for partially labelled mixed-type data with granular ball,” Appl. Intell., vol. 53, no. 19, pp. 22467–22487, 2023. \[24\] Y. K. Xiao, Y. S. An, T. Li, N. Q. Wu, W. He, and P. Li, “Autonomous driving policy learning from demonstration using regression loss function,” Knowl.-Based Syst., vol. 298, no. 8, 2024, Art. no. 111766. \[25\] L. Liu, Q. M. Fu, and Y. Lu, “A two-stage feature selection method for energy consumption prediction via deep reinforcement learning,” J. Building Eng., vol. 80, no. 1, 2023, Art. no. 108044. \[26\] X. L. Yang, H.M. Chen, T. R. Li, J. H.Wan, and B. B. Sang, “Neighborhood rough sets with distance metric learning for feature selection,” Knowl.- Based Syst., vol. 224, no. 19, 2021, Art. no. 107076. \[27\] E. Z. Zhu, Z. H. Wang, F. Liu, and Z. J. Ma, “An improved K-means clus tering algorithm based on dynamic initial cluster center determination and hierarchical clustering,” in Proc. IEEE 25th Int. Conf. Comput. Supported Cooperative Work Des., 2022, pp. 170–176. \[28\] B. Yu, R. H. Xu, Z. S. Xu, and J. H. Dai, “Optimizing group-oriented multiple attribute decision-making method based on dominance-based rough set model with advantaged (disadvantaged) neighborhoods,” Eng. Appl. Artif. Intell., vol. 124, 2023, Art. no. 106602. \[29\] B. Yu, Z. J. Zheng, Z. Y. Xiao, Y. Fu, and Z. S. Xu, “A large-scale group decision-making method based on group-oriented rough dominance relation in scenic spot service improvement,” Expert Syst. Appl., vol. 233, no. 15, 2023, Art. no. 120999. \[30\] L. Sun, Q. F. Zhang, W. P. Ding, and J. C. Xu, “Fuzzy neighborhood based manifold learning and feature weight matrix for multil abel feature selection,” Knowl.-Based Syst., vol. 299, no. 5, 2024, Art. no. 112125. \[31\] J. S. Liu, J. Y. Hao, Y. Ma, and S. Y. Xia, “Unlock the cognitive gener alization of deep reinforcement learning via granular ball representation,” in Proc. Mach. Learn. Res., 2024, pp. 31062–31079. \[32\] H. Ghadiri and E. Hajizadeh, “Designing a cryptocurrency trading system with deep reinforcement learning utilizing LSTM neural networks and XGBoost feature selection,” Appl. Soft Comput., vol. 175, 2025, Art. no. 113029. \[33\] X. Y. Su, Z. Yuan, B. Y. Chen, D. Z. Peng, H. M. Chen, and Y. K. Chen, “Detecting anomalies with granular-ball fuzzy rough sets,” Inf. Sci., vol. 678, 2024, Art. no. 121016. \[34\] J. Yang et al., “Constructing three-way decision with fuzzy granular ball rough sets based on uncertainty invariance,” IEEE Trans. Fuzzy Syst., vol. 33, no. 6, pp. 1781–1792, Jun. 2025, doi: 10.1109/TFUZZ.2025.3536564. \[35\] L. Sun, W. J. Du, W. P. Ding, Q. Long, and J. C. Xu, “Granular ball-based fuzzy multi-neighborhood rough set for feature selection via label enhance ment,” Eng. Appl. Artif. Intell., vol. 145, no. 1, 2025, Art. no. 110191. \[36\] L. Sun, Q. Zhang, W. Ding, T. Wang, and J. Xu, “Fuzzy granular ball clustering-based partial multilabel feature selection with fuzzy mutual information,” IEEE Trans. Emerg. Topics Comput. Intell., vol. 9, no. 1, pp. 590–606, Feb. 2025. \[37\] X. Y. Zhang and W. C. Zhao, “Uncertainty measures and feature selec tion based on composite entropy for generalized multi-granulation fuzzy neighborhood rough set,” Fuzzy Sets Syst., vol. 486, no. 15, 2024, Art. no. 108971. \[38\] L. Sun, S. S. Si, and W. P. Ding, “Two-stage feature selection via fusing fuzzy multi-neighborhood rough set with binary whale optimization for imbalanced data,” Inf. Fusion, vol. 94, pp. 91–108, 2023. \[39\] J. F. Jiang, X. Y. Zhang, and Z. Yuan, “Feature selection for classification with Spearman’s rank correlation coefficient-based self-information in divergence-based fuzzy rough sets,” Expert Syst. Appl., vol. 249, no. 1, 2024, Art. no. 123633. \[40\] X. L. Yang, H. M. Chen, T. R. Li, and C. Luo, “A noise-aware fuzzy rough set approach for feature selection,” Knowl.-Based Syst., vol. 250, no. 17, 2022, Art. no. 109092. \[41\] T. Li, Z. H. Zhan, J. C. Xu, Q. Yang, and Y. Y. Ma, “A binary in dividual search strategy-based bi-objective evolutionary algorithm for high-dimensional feature selection,” Inf. Sci., vol. 610, pp. 651–673, 2022. \[42\] L. Sun, X. Y. Wang, W. P. Ding, and J. C. Xu, “Two-stage fuzzy neighborhood-based feature reduction with binary whale optimization al gorithm for imbalanced data classification,” Knowl.-Based Syst., vol. 256, no. 28, 2022, Art. no. 109849. \[43\] J. C. Xu and C. S. Zhou, “Feature selection based on multi-perspective entropy of mixing uncertainty measure in variable-granularity rough set,” Appl. Intell., vol. 54, no. 1, pp. 147–168, 2024.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:13:22 UTC from IEEE Xplore. Restrictions apply.

