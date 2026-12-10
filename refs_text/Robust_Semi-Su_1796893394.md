<!-- Page 1 -->

IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026 4587

# Robust Semi-Supervised Feature Selection With

# Multi-Granularity Zentropy Modeling

Kehua Yuan , Duoqian Miao , Weiping Ding , Senior Member, IEEE, Witold Pedrycz , Life Fellow, IEEE, and Yiyu Yao

Abstract—High-dimensional and weakly supervised (HiDWS) data present significant challenges for traditional machine learn ing and pattern recognition. Although semi-supervised feature selection has shown effectiveness in improving the quality of HiDWS data, existing methods remain sensitive and lack robust ness due to the unreliability of unlabeled data learning and the uncertainty in modeling processes. Hence, this study focuses on a multi-granularity zentropy modeling (Ze-MGM) framework with model-agnostic for highly-accuracy and robust semi-supervised feature selection. Unlike existing methods, Ze-MGM does not rely on specific settings such as rough or fuzzy set assumptions and can effectively capture the granularity of information under high-dimensional and weakly supervised data scenarios. Specifi cally, we first introduce a strategic soft label (S2−Label) learning method that integrates object proximity and classification cer tainty to reduce uncertainty between features and labels. This method also enables the selection of compatible instances, thereby mitigating the negative impact of incompatible objects on label learning. Subsequently, a multi-granularity knowledge space and zentropy uncertainty measure are constructed by analyzing the hierarchical relationships among labels, decisions, and specific classes, which enables accurate multi-granularity knowledge rep resentation and multi-granularity uncertainty characterization in HiDWS data modeling processing. Finally, two multi-granularity significance measures based on multi-granularity uncertainty are defined for feature evaluation and selection via a semi-supervised paradigm. Extensive experiments on multiple benchmark datasets demonstrate that the proposed Ze-MGM method achieves superior generalization performance and robustness compared to state-of the-art methods.

Index Terms—Granular computing, semi-supervised learning, feature selection, data mining, uncertainty.

Received 29 May 2025; revised 11 November 2025; accepted 16 December 2025. Date of publication 24 December 2025; date of current version 6 March 2026. This work was supported by the National Natural Science Foundation of China under Grant 624B2104, Grant 62576251, and Grant 62376198. Rec ommended for acceptance by A. K. Roy-Chowdhury. (Corresponding author: Duoqian Miao.) Kehua Yuan and Duoqian Miao are with the School of Computer Sci ence and Technology, Tongji University, Shanghai 201804, China (e-mail: yuan945527632@163.com; dqmiao@tongji.edu.cn). Weiping Ding is with the School of Artificial Intelligence and Computer Science, Nantong University, Nantong 226019, China (e-mail: dwp9988@163.com). Witold Pedrycz is with the Department of Measurement and Control Sys tems, Silesian University of Technology (SUT), 44-100 Gliwice, Poland, also with the Department of Electrical and Computer Engineering, University of Alberta, Edmonton, AB T6G 2R3, Canada, and also with the Research Center of Performance and Productivity Analysis, Istinye University, 34010 Istanbul, Türkiye (e-mail: wpedrycz@ualberta.ca). Yiyu Yao is with the Department of Computer Science, University of Regina, Regina, SK S4S 0A2, Canada (e-mail: Yiyu.Yao@uregina.ca). Digital Object Identifier 10.1109/TPAMI.2025.3647921 I. INTRODUCTION L OW-QUALITY data is increasingly becoming a com monplace challenge in data science and machine learn ing \[1\], \[2\]. Highly accurate extraction of reliable patterns and knowledge from this low-quality data is a hot and challenging problem in intelligent data analysis processing \[3\], \[4\], \[5\]. In practice, low-quality data often exhibit complex characteristics such as multimodal diversity, high-order correlations, and con tinuous evolution, which significantly increase uncertainty in data processing and model construction \[6\], \[7\]. Particularly, the phenomenon of missing labels, also called HiDWS data, further enhances learning challenges due to human errors in record-keeping, high acquisition costs, and sensing technology constraints \[8\], \[9\], \[10\]. This issue is particularly prevalent in high-dimensionality scenarios. Consequently, effectively ex ploiting the latent structure of unlabeled data is necessary for robust and generalizable modeling. Semi-supervised learning (SSL) has shown strong potential by jointly utilizing labeled and unlabeled samples \[11\], \[12\], \[13\]. Within SSL, semi-supervised feature selection (SSFS) is particularly effective for high-dimensional data reduction, as it combines supervised guidance with structural insights from unlabeled data \[14\], \[15\], \[16\], \[17\]. Despite its success, SSFS still faces two significant challenges: (1) High sensitivity to the quality of unlabeled data, as the effectiveness of model training is significantly affected by the unlabeled data structure and the pseudo-labels reliability; and (2)Limited robustness in feature selection, since the inherent uncertainty in both data structure and the modeling process makes it difficult to ensure stable and accurate assessments of feature evaluation, often resulting in suboptimal feature subsets. Therefore, developing an effective and robust approach to mitigate the inherent uncertainty while fully exploiting data structure in HiDWS becomes essential for advancing semi-supervised feature selection. To address the first challenge, several studies exploit geomet ric and statistical structures resulting from unlabeled data \[18\], \[19\], \[20\], \[21\]. For example, Sheikhpour et al. \[20\] enhanced structure modeling via Hessian-based graphs. Li et al. \[21\] extended the uncorrelated constraint framework based on ridge regression, where unlabeled samples provide geometric struc tural information. Others adopt metric-adaptive strategies using discernibility matrices or correlation measures \[22\], \[23\]. How ever, most fail to capture implicit relationships between labeled and unlabeled samples. In contrast, pseudo-labeling methods offer better integration. Techniques include spatial filtering \[24\],

0162-8828 © 2025 IEEE. All rights reserved, including rights for text and data mining, and training of artificial intelligence and similar technologies. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 2 -->

4588 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

binary hashing \[25\], and fuzzy rough sets \[26\]. Nevertheless, these methods suffer from two main issues: (1) Inter-class consistency assumption: They primarily focus on intra-class similarity or membership degrees while neglecting inter-class variability and the underlying data distribution, potentially in troducing bias in label inference; and (2) Sample compatibil ity assumption: The assumption that all samples are equally compatible and necessary for label propagation is inconsistent with real-world scenarios, which can degrade the accuracy of unlabeled data learning and model robustness. Therefore, a more effective label learning method that explicitly accounts for intra-class diversity and sample compatibility is crucial for enhancing learning effectiveness in partially labeled data. To address the second challenge, recently efforts integrat ing uncertainty quantification have been proposed to enhance SSFS robustness \[27\], \[28\], \[29\], \[30\], \[31\], \[32\], \[33\]. For instance, Goffo et al. \[28\] designed a graph-based framework capturing feature relevance and redundancy via label mutual information. In unsupervised settings, Li et al. \[33\] leveraged Bayesian variational learning to model uncertainty. In particular, multi-granularity computing methods offer a new perspective on uncertainty measure by simulating human cognitive and reasoning mechanisms across multiple granularity levels when handling complex problems \[34\], \[35\], \[36\], \[37\], \[38\], \[39\]. Zhang et al. \[34\] proposed combination entropy on similarity for heterogeneous data. Xu et al. \[35\] introduced a composite en tropy tailored to distributions for feature evaluation. To support multi-scale data, Sang et al. \[38\] developed fuzzy rough combi nation entropy on a optimal scale for feature selection.Moreover, Yuan et al. \[39\] investigated a zentropy-based measure that integrates the granularity structure of rough sets for attribute reduction. Additionally, granular ball-based approaches \[40\], \[41\] have emerged, combining clustering and granularity for efficient selection. Although these uncertainty-aware methods have demonstrated promising results, two key issues remain: (1) Assumption-specific modeling: Existing uncertainty modeling strategies, such as approximation accuracy in rough set, belief and plausibility in Dempster-shafer theory, confidence interval in probabilistic graph, are often limited to specific modeling assumptions, which hinders their generalizability in diverse domains and learning paradigms; and (2) Single granular level modeling: Most approaches focus on modeling uncertainty at a single granularity level, overlooking the hierarchical structures and interactions inherent in both data and models. Therefore, developing a generalizable and robust multi-granularity uncer tainty modeling framework is critical for high-dimensional and weakly supervised learning scenarios. Inspired by the preceding discussion, this paper introduces a generalizable multi-granularity zentropy modeling framework focusing on the perspective of multi-granularity uncertainty. This approach enables robust and effective feature selection by capturing uncertainty across different granularities. The main contributions of the study are as follows: 1) A generalizable multi-granularity modeling framework: We develop a multi-granularity zentropy modeling frame work with model-independent for knowledge acquisition quantitation in HiDWS data, which breaks the limitations of specific model-dependent in granular computing by the multi-granularity modeling in the intrinsic data structure. 2) A novel soft label strategy learning method: We provide a new S2−Label method based on strategic object selec tion and evaluation to enhance label inference accuracy in semi-supervised learning. Compared with the existing boolean and soft learning methods, it has a more precise and robust ability to label learning by jointly considering data multi-granularity distribution and uncertainty. 3) An effective zentropy uncertainty measure mechanism: We propose a zentropy uncertainty measure based on multi-granularity knowledge space, which can explicitly analyze and measure uncertainty in HiDWS data. It is a generalized and principled approach that significantly enhances knowledge quantification capability by consid ering the granularity of hierarchy and interaction. 4) A robust semi-supervised feature selection strategy: We design a robust feature selection strategy based on Ze MGM, which effectively reduce the redundant features’ impact and improve HiDWS data quality. Extensive ex periments on benchmark datasets demonstrate its high accuracy and robustness compared with other methods. The remainder of this paper is organized as follows. Section II introduces some basic concepts. The proposed Ze-MGM is pre sented in Section III. Section IV describes the multi-granularity reduction strategy for partially labeled data. Experimental re sults and analyses are provided in Section V. Finally, Section VI concludes the paper and outlines future research directions.

II. PRELIMINARIES

Considering that the proposed Ze-MGM leverages the multi granularity zentropy modeling to address the challenge of partial label feature selection, this section provides a brief overview of the fundamental concepts related to HiDWS, information gran ulation, and zentropy modeling, with more detailed discussions available in \[42\], \[43\], \[44\].

A. Problem Definition

The high-dimensional and weakly supervised data can be represented as a triplet HiDW S =(O, A∪L), where:  O = OL ∪OU represents the universe consisting of n objects, with OL = {xi}n1 i=1 denoting the set of labeled objects and OU = {xj}n2 j=1 representing the set of unla beled objects.  A = {a1,a2,...,am} is the set of conditional features. For any a ∈A and x ∈O, a(x) denotes the feature value of object x with respect to feature a.  L = LL ∪LU is the decision label set corresponding to O, where LL contains the labels for the objects in OL, and LU contains the labels for the objects in OU . For any x ∈OU , the decision label LU (x) is marked as ∗. With respect to the label information, the labeled objects are divided into classes as OL/LL = {Y1,Y2,...,Ys}. Without loss of generality, we assume that no new class label inLU differs from those in LL. When the unlabeled object set OU is empty, the partial decision system is called supervised data.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 3 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4589

To improve model performance and reduce computational complexity in HiDWS data, feature selection has been widely studied as a crucial technique. From an information theoretic perspective, the objective is to identify a feature subset that minimizes uncertainty, which can be formulated as follows. Definition 1 \[42\]: Given a HiDW S =(O, A∪L). Let S∗ be a subset of A. It is considered optimal if it satisfies:

S∗ = arg min S⊆A,|S|≤m J (S), (1)

where J is an uncertainty evaluate function. In practice, exhaustively searching for the global optimal solution is highly time-consuming or infeasible. Therefore, it is common to seek a locally optimal solution S∗ that achieves a better evaluation score than the initial candidates in J .

B. Multi-Granularity Knowledge Characterization

Information granules are the basic units that intuitively char acterize complex problem constructs, which play a fundamental role in cognitive learning and decision activities. Among various granulation techniques, the fuzzy similarity relation provides an intuitive and practical approach and has been extensively uti lized in supervised, semi-supervised, and unsupervised learning scenarios. Definition 2 \[42\]: Given a HiDW S =(O, A∪L). For any B⊆A, the relation RB : O×O→ \[0, 1\] is called a fuzzy similarity relation on B if it satisfies the following properties: 1) Reflexivity: ∀x ∈O, RB(x, x)=1; 2) Symmetry: ∀x, y ∈O, RB(x, y)= RB(y, x). For any x ∈O, the fuzzy similarity object granule of x in terms of B is expressed as:

\[x\]RB = \[x\]RB (x1)

x1 + \[x\]RB (x2)

x2 + ··· + \[x\]RB (xn)

xn , (2)

where \[x\]RB (xi)= RB(x, xi) represents the membership de gree of object xi (i =1, 2,...,n) to granule \[x\]RB . The cardi nality of the granule, denoted as |\[x\]RB |, is computed as:

|\[x\]RB | = n

i=1 \[x\]RB (xi). (3)

The fuzzy object granules of O induced by the similarity relation RB are collectively represented as: GO RB = {\[x1\]RB , \[x2\]RB ,..., \[xn\]RB }. (4) In practical applications, fuzzy granulation methods based on distance functions are commonly employed due to their intuitive and computationally efficient characteristics. Let B⊆A and for all x, y ∈O, consider the fuzzy similarity relation defined by RB(x, y)= e−dB(x,y) , where dB(x, y) represents the distance between x and y induced by B. For any subset C⊆B⊆A, the fuzzy object granules exhibit variations in granulation thickness, such that GO RB ⊆GO RC .

C. Zentropy in Rough Sets

Entropy \[45\], defined on a given probability distribution, is an effective tool for characterizing systems uncertainty. How ever, it operates under single-level conditions, which limits the capture of the multi-granularity structure inherent in knowledge Fig. 1. Relationship among multiple levels. (a) At level m, there are s subconfigurations, where each subconfiguration can be decomposed into finer subconfigurations at level g. (b) Similarly, each subconfiguration at level g determines the overall performance of configurations at coarser level m.

acquisition and computational processes. The zentropy measure relying on rough sets was introduced to address this limitation, as illustrated in Fig. 1, extending traditional entropy concepts to handle multi-level structures \[44\], \[46\]. This approach has proven particularly successful in thermal negative expansion of Fe3Pt and uncertainty measurement \[46\], \[47\]. In a decision information system I =(O, A∪L), the zentropy measure is designed to characterize uncertainty under the rough set context. Definition 3 \[44\]: Given a I =(O, A∪L), where O/L = {Y1,Y2,...,Ys}. For any B⊆A and Yi ∈O/L, the neigh borhood lower and upper approximations of Yi are defined as follows: RB(Yi)= {x ∈ O|Nδ B(x) ⊆ Yi},

RB(Yi)= {x ∈ O|Nδ B(x) ∩ Yi = ∅}. (5)

where Nδ B(x)= {y ∈ O|dB(x, y) ≤ δ} is the neighborhood similarity class of x under B. The pair < RB(Yi), RB(Yi) > is called neighborhood approximation space. As pointed out in \[44\], the rough approximation process is influenced by four granular levels, gradually refining from the target decision to the approximation set, similarity class, and specific objects. To accurately capture the information presented at different levels, the zentropy measure is proposed. Definition 4 \[43\]: Given a I =(O, A∪L), where O/L = {Y1,Y2,...,Ys}. For any B⊆A and Yi ∈O/L, with < RB(Yi), RB(Yi) > being the neighborhood approximation space, the zentropy measure is defined as follows:

ZB(O)= − s

i=1 pi log pi + s

i=1 piZi, (6)

where − s i=1 pi log pi is the external entropy, reflecting the current information. The Zi denotes the internal entropy of the i-th granule, which can be further decomposed using the same formula as in (6) at finer levels. In uncertainty measure and feature selection, this zentropy measure has shown strong robustness and effectiveness in multi granularity data analysis \[43\], \[44\]. However, it is subject to two primary limitations: (1) it is inherently restricted to fully labeled datasets, which hinders its applicability in scenarios involving partial label learning; and (2) it is constrained by the specific rough approximation process, resulting in high computational complexity and a lack of generalizability, thus restricting its

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 4 -->

4590 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

broader applicability across various domains. Therefore, a uni versal framework that can accommodate partial label learning while enhancing computational efficiency and generalization across diversion is necessary.

III. MULTI-GRANULARITY ZENTROPY MODELING

Considering the inherent multi-granularity characteristic in data processing and modeling, this section introduces a multi granularity zentropy model for high-dimensional and weakly supervised data. Compared with existing methods, the proposed framework enhances robustness and effectiveness, offering a generalizable solution across diverse scenarios.

A. Strategic Soft Label Learning Method

This subsection introduces a label learning method for HiDWS data that involves two key steps: 1) a strategic selection mechanism for identifying data points compatible with the la beled data distribution and 2) a soft learning method for handling unlabeled data. The first step selects a compatible subset of unlabeled data, OU sub ⊆OU , where compatibility refers to the lower proximity of objects to the existing decision classes in the feature space. Definition 5: Given a HiDW S =(O, A∪L), where O = OL ∪OU and OL/LL = {Y1,Y2,...,Ys}. The compatible ob jects can be formulated as follows:

OU sub =  x ∈OU  A(x) − A(Yj )A ≤ σˆA(Yj ), ∃Yj ∈OL/LL , (7)

where ·A denotes the Euclidean distance on the feature set A, A(Yj ) and σˆA(Yj ) are the mean and standard deviation,

respectively, of j−th class Yj within the A. By removing out-of-distribution objects from OU , we con struct a strategically selected universe O = OL ∪OU sub as de fined above. Here, out-of-distribution refers to objects that are located far from all decision classes in the feature space. In the second step, a soft label learning method is applied to these “friendly” objects, effectively utilizing information within the weakly supervised data. Definition 6: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. For any Yj ∈ OL/LL and x ∈OU sub, the classify certainty of x to Yj is computed as follows:

Φo x(Yj )=  y∈Yj e − a(x)−a(y)A 1+ˆσA(Yj )

|Yj | , (8)

where |Yj | is the cardinality of objects in Yj . Then, the classify certainty of x to each decision class can be obtained as

Φo x = {Φo x(Y1), Φo x(Y2),..., Φo x(Ys)}. (9) From the above equations, this defined certainty measure considers the similarity between x and other objects in the same class Yj and the intra-class distribution, thus providing Algorithm 1: S2-Label learning Algorithm.

a comprehensive method for handling unlabeled data. More over, considering the differences among different classes, the inter-class separation is further refined to classify certainty. Definition 7: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. For any Yj ∈ OL/LL and x ∈OU sub, the refined classify certainty of x to Yj is computed as follows:

Φx(Yj )= Φo x(Yj )  i =j Φo x(Yi) . (10)

Based on the above definitions, the soft label for object x ∈ OU sub can be computed as: Y˜ j (x)= Φx(Yj ) s i=1 Φx(Yi) . (11)

Thus, the soft label vector for x ∈OU sub is defined asL˜U (x)= {Y˜ 1(x), Y˜ 2(x),..., Y˜ s(x)}. Similarly, for x ∈OL, the label vector L˜L(x) will be a unit vector with s dimensions, where Y˜ i(x)=1 if LL(x)= Yi, and 0 otherwise. All the label vector of objects in O is recorded as L˜. The S2-Label learning approach provides a more informative and nuanced alternative to Boolean labels. By considering the class standard deviation and comparing the relative classification certainty of the current class with that of other classes, it effec tively captures both the intra-class distribution and inter-class separation. The detailed process is illustrated in Fig. 2 and Algorithm 1. In step I, this strategic selection reduces semi supervised learning errors by excluding out-of-distribution or “unfriendly”. The time complexity of this step is O(n1m +

n2sm), where n1 is the number of labeled samples, n2 is the number of unlabeled samples, m is the feature dimensionality,

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 5 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4591

Fig. 2. S2-label learning process. The labeled data in OL is first partitioned into s granules. Subsequently, compatible objects are identified by difference criteria defined by (7). Finally, the soft labels are derived based on the intra-class distribution in (8) and inter-class separation in (10).

s is the number of class centers. Meanwhile, in step II, soft labels are assigned to the n 2 selected unlabeled instances by jointly considering intra-class similarity and inter-class sepa ration across s classes, which has a complexity of O(n 2sm). Therefore, the whole time complexity of S2-Label learning algorithm algorithm is O(n1m +(n2 + n 2)sm).

B. Multi-Granularity Knowledge Space Construction

Multi-granularity computing has emerged as a method that collaborates across multiple levels of granularity to discover the latent knowledge within data. To comprehensively capture the granularity information in HiDWS data, this subsection presents the multi-granularity knowledge space construction through re lation granulation. Definition 8: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub andL = LL ∪LU . The universeO can be observed at the first granularity level based on label information, which induces the following granulation: G1(L)= {G1 1 (L), G1 2 (L)}, (12) where G1 1 (L)= {x ∈O |L(x) ∈LL} and G1 2 (L)= {x ∈ O |L(x) ∈L/ L}. Specifically, for each granuleG1 i (L) ∈G1(L), where i =1, 2, the granule is further refined as follows: G1 i (L)= {G2 i1(Y1), G2 i2(Y2),..., G2 is(Ys)}, (13)

where G2 ij (Yj )= Y˜ j (x1) x1 + Y˜ j (x2) x2 + ··· + Y˜ j (x n) x n represents the j-th decision granule at the second granularity level. Here, Y˜ j (xr)is the soft label of xr ∈O associated with Yj , as defined in Definition 7. Furthermore, by examining the relationships among the ob jects, each decision granule can be further refined.

G2 ij (Yj )= {G3 ij1(x1), G3 ij2(x2),..., G3 ijw(xw)}, (14) where j =1, 2,...s, w being the object number in the granule G2 ij (Yj ), G3 ijr(xr)=\[xr\]Rλ A = Rλ A(xr,x1) x1 + Rλ A(xr,x2) x2 + ··· + Rλ A(xr,x|G1 i (L)| )

x|G1 i (L)| , and Rλ A(xr,xj )=0 when it lower than λ. Here, the binary relation RA is defined as follows.

Rλ A(x, y)= e− a(x)−a(y)2 A δ2 , (15)

where δ2 is an adjustment parameter that controls the sensitivity of the similarity measure. According to \[48\], setting δ2 as the 20th percentile of a(x) − a(y)2 A computed over all object pairs (x, y) ∈G1 i (L) provides robustness against outliers and ensures local adaptabil ity. Following this strategy, the resulting object granules remain stable and well-structured, thus enhancing the reliability of the multi-level granule construction process. The above Definition 8 outlines the multi-granularity knowl edge space construction, including the label, decision, and object hierarchical levels. Unlike existing approaches, the proposed framework avoids reliance on specific models and exhibits greater generalizability when applied to HiDWS data. Several theoretical properties are established to investigate further how the multi-granularity knowledge space evolves with respect to the feature space and the parameter λ as follows. Property 1: Given a HiDWS =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. Let the object level granule induced by B and λ be denoted as G3,B,λ ijw , where i =1, 2, j =1, 2,...,s, and w is the number of objects in decision granule G2 ij (Yj ). Then, the following properties hold: 1) Monotonicity with features: For C⊆B, G3,B,λ ijw ⊆G3,C,λ ijw ; 2) Monotonicity with λ: For λ1 ≤ λ2, G3,B,λ1 ijw ⊇G3,B,λ2 ijw . Proof: These properties follow directly from Definition 8.

 For 1), from (14), we have G3,B,λ ijw = |G1 i (L)| r=1 Rλ B(xr,x r) x r , where the binary relation Rλ B is defined in (15). When C⊆ B, the similarity measure becomes less discriminative, i.e., Rλ B ⊆Rλ C, which implies that G3,B,λ ijw ⊆G3,C,λ ijw .  For 2), similarly, for λ1 ≤ λ2, the corresponding similarity relation satisfies Rλ1 B ⊇Rλ2 B , leading to larger granules when using λ1. Thus, G3,B,λ1 ijw ⊇G3,B,λ2 ijw . As demonstrated in Property 1, the object granules in multi granularity knowledge space exhibit monotonic behavior with respect to the changes in feature subset and λ. In contrast, the granules at label and decision levels are determined by the inherent data structure and S2-Label learning method. Across the entire multi-granularity space, granule numbers increase monotonically from coarser to finer levels. This hierarchical relationship can be formally stated as follows. Theorem 1: Let S⊆B, the G1(L), G1 i (L), G2 ij (Yj ) for i = 1, 2, j =1, 2,...,s are the granules in the induced multi granularity knowledge space. Then, the following holds.

|G1(L)|≤  2

i=1 |G1 i (L)|≤  2

i=1 s

j=1 |G2 ij (Yj )|. (16)

Proof: The theorem is proved as follows. 1) According to (12) and (13), the |G1  (L)| =2 and 2 i=1 |G1 i (L)| =2 s. Since the number of decision classes s ≥ 1, it is evident that |G1(L)|≤ 2 i=1 |G1 i (L)|. 2) According to (14), |G2 ij (Yj )| = w, where each G2 ij (Yj ) contains at least one object xw. Therefore, 2 i=1 s j=1

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 6 -->

4592 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

Fig. 3. The multi-granularity knowledge space construction in HiDWS data.

TABLE I BASIC DESCRIPTION OF SIXTEEN BENCHMARK DATASETS

|G2 ij (Yj )|≥ 2s. This implies that 2 i=1 |G1 i (L)|≤ 2  i=1 s j=1 |G2 ij (Yj )|. By combining the above 1) and 2), the theorem is proved. The above granulation process results in a multi-granularity structure with three levels, including: label granularity, decision granularity, and object granularity. Particularly, with the increase of granule number at different levels, the granularity information is refined accordingly, as illustrated in Fig. 3. Consequently, the information at each granularity must be considered within the entire dataset. This granulation approach aligns with the systematic thought of zentropy method. Therefore, an effective uncertainty measure with zentropy modeling is essential for managing uncertainty in the HiDWS data.

C. Multi-Granularity Zentropy Uncertainty Measure

According to the multi-granularity knowledge space analysis introduced in Section III-B, this subsection develops a novel multi-granularity zentropy uncertainty measure mechanism to accurately handle uncertainty information in partially labeled data learning. Unlike existing zentropy-based approaches \[27\], \[43\], \[44\], which are often constrained by specific model as sumptions or the requirement of fully labeled data, the proposed method introduces a unified and flexible framework tailored for HiDWS scenarios. Notably, it can naturally degenerate into a supervision scenario, demonstrating its generality and compat ibility with existing paradigms. Definition 9: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. For B⊆A, the multi-granularity zentropy uncertainty measure of O on B is defined as:

MZ B (O )= −  2

i=1 pilogpi +  2

i=1 piMZ i , (17)

where p1 = |G1 1 (L)| |G1(L)| = |LL| |L| and p2 = |G1 2 (L)| |G1(L)| = |LU | |L| are the prob ability induced by (12). The MZ i , internal entropy of the i-th granule, can be decomposed into as follows.

MZ i = − s

j=1 pij logpij + s

j=1 pijMZ ij , (18)

where pij = |G2 ij (Yj )| |G1 i (L)| =  x∈G1 i (L) |Y˜ j (x)| s j=1  x∈G1 i (L) |Y˜ j (x)| is the probability of the j-th decision granule in G1 i (L), with finer similarity granules providing additional refinement.

MZ ij = − nij

w=1 pijwlogpijw, (19)

where nij is the object number in G1 i (L) classed to Yj via the soft label maximum principle, and pijw = |\[xw\]RB∩Y˜ j | |\[xw\]RB | quantifies the certainty of xw to Yj . The proposed multi-granularity zentropy uncertainty measure accurately captures both the granularity structure and the interac tion information embedded in the multi-granularity knowledge space illustrated in Fig. 3. Unlike traditional approaches lim ited to a rough approximation structure, this measure provides a generalizable granulation-based framework for uncertainty quantification. As the decision system evolves, the measure adapts accordingly. Based on this formulation, several related properties can be derived as follows. Property 2: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. For any B⊆A, MZ B (O ) is the multi-granularity zentropy uncertainty measure

of O on B. Then, the following properties hold. 1) Non-negativity: MZ B (O ) ≥ 0; 2) Degenerate case: If OU sub = ∅, MZ B (O )=

− s j=1 p1j logp1j + s j=1 p1jMZ ij ; 3) Unit vector case: If \[x\]RB is a unit vector for ∀x ∈O , MZ 1 = − s j=1 p1j logp1j , MZ 2 = − s j=1 p2j logp2j − s j=1 p2j n2j w=1 Y˜ j (xw)logY˜ j (xw); 4) Maximum change: For S⊆B, the change amount  = |MZ S (O ) − MB B (O )|≤ n 2 s log2. Proof: This property can be derived from Definitions 8 and 9.  For 1), all the probability in this measure are larger or equal to 0 according to Definition 9, thus MZ B (O ) ≥ 0 holds.  For 2), when OU = ∅, it follows that p2 = |LU | |L| =0. In this case, the system entropy will be determined by the decision granularity and object granularity. Thus, the entropy measure MZ B (O ) simplifies to MZ B (O )=

− s j=1 p1j logp1j + s j=1 p1jMZ ij .  For 3), when \[x\]RB is a unit vector, the probability pijw = |\[x\]RB∩Y˜ j | |\[x\]RB | equals 1 for x ∈G2 1j (Yj ) and Y˜ j (x) for x ∈ G2 2j (Yj ), according to Definition 9. As a result, MZ 1j =0 and MZ 2j = n2j w=1 Y˜ j (xw)logY˜ j (xw) for j =1, 2,...,s.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 7 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4593

Fig. 4. The multi-granularity zentropy modeling framework for semi-supervised feature selection.

Fig. 5. The classification accuracy of different label learning methods on some datasets under nine proportions of missing labels.

Therefore, the entropy measure simplifies to MZ 1 = − s j=1 p1j logp1j and MZ 2 = − s j=1 p2j logp2j − s j=1 p2j n2j w=1 Y˜ j (xw)logY˜ j (xw).  For 4), according to Definition 9, the variation in multi-granularity zentropy measure depends on the changes in entropy at the object granules, as defined in (19). Consider the case where the neighborhood granule \[xw\]RB contains only the object xw, i.e., \[xw\]RB (xw)=1 and \[xw\]RB (xj )=0 for all xj = xw. In this situation, pijw = |\[xw\]RB∩Y˜ j | |\[xw\]RB | =1, and the corresponding entropy component MZ ij reaches its minimum value, i.e., MZ ij =0. On the other hand, when the label distribution within the granule is

most uncertain-specifically when pijw = |\[xw\]RB∩Y˜ j | |\[xw\]RB | = 1 2 , the entropy MZ ij achieves its maximum, with MZ ij = nij 2 log 2. Currently, the full zentropy at object level i is given by MZ i = − s j=1 pij log pij + s j=1 pij · nij 2 log 2, where the second summation term satisfies the following inequal ity: s j=1 pij · nij 2 log 2 ≤ s j=1 nij sni · nij 2 log 2. Therefore, the total maximum change in the zentropy across all objects is:

 = ( n 2 s

j=1 n2 1j + n1 s

j=1 n2 2j )

- 

log 2 2sn1n 2 .

By applying the Cauchy-Schwarz inequality, we obtain an upper bound:

≤  n 2n2 1 + n1n  2 2 

- 

log 2 2sn1n 2 = n 2s log 2,

where n = n1 + n 2. In Property 2, key characteristics such as non-negativity, maximal variation, degeneracy, and the unit vector case are discussed. Among them, monotonicity with respect to changes in the feature space is particularly critical in the feature selection process, as it directly impacts the design of selection strategies in specific algorithms. In the following, we formally present and prove the monotonicity of the proposed measure. Theorem 2: Given a HiDW S =(O , A∪L), where O = OL ∪OU sub and OL/LL = {Y1,Y2,...,Ys}. For S⊆B, MZ S (O ) and MZ B (O ) are indistinguishable.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 8 -->

4594 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

Algorithm 2: The Proposed SSFS via Ze-MGM.

Proof: When S⊆B, it follows from (15) that \[x\]RB ⊆ \[x\]RS .

However, the quantities |\[x\]RS ∩Y˜j | |\[x\]RS | and |\[x\]RB∩Y˜j | |\[x\]RB | are not directly comparable for j =1, 2,...,s. Consequently, MZ ij exhibits non-monotonic behavior. As a result, MZ S (O ) and MZ B (O ) become indistinguishable. The above theorem indicates that there is no monotonicity in MZ S (O ) with the variation of feature subsets, which inevitable includes some redundant features when heuristic strategies are employed. Consequently, redundant feature elimination is nec essary in the feature selection process.

IV. SEMI-SUPERVISED FEATURE SELECTION BASED ON ZE-MGM

By integrating the proposed multi-granularity zentropy mod eling in Section III, this section investigates a semi-supervised feature selection strategy grounded in the multi-granularity in formation in HiDWS, which effectively captures the intrinsic granular structure of partially labeled data. In particular, we also summarize the overall procedure of the proposed multi granularity zentropy modeling framework.

A. Multi-Granularity Reduction Guarantee

The ultimate objective of feature selection is to identify a subset of features that enhances the learning process while preserving the integrity of the information. Accordingly, feature reduction is formalized in the following definition. Definition 10: Given a HiDW S =(O, A∪L), whereO = OL ∪OU sub is the universe after strategic selection method. For any H⊆A, H is called a feature reduction of A if it has the following properties: 1) MZ H(O ) ≤ MZ A(O ); 2) For ∀h ∈H, MZ H(O ) > MZ H−{h}(O ). According to the above two conditions in Definition 10, the final selected subset retains the original information content while each feature is indispensable. Furthermore, we introduce inner and outer critical measures to evaluate and select the most informative features during the selection process. Definition 11: Given a HiDW S =(O, A∪L), whereO = OL ∪OU sub is the universe. For ∀a ∈A, the inner critical mea sure of a relative to A is defined as follows: Inner(a, A)= MZ A−{a}(O ) − MZ A(O ). (20)

Similarly, for B⊆A and b ∈A−B, the outer critical mea sure of b relative to B is defined as follows: Outer(b, B)= MZ B−{b}(O ) − MZ B (O ). (21)

As the aforementioned critical measures in Definition 11, if Inner(a, A) > 0, the feature a is considered critical relative to Aand is referred to as a core feature. Similarly, ifOuter(b, B) > 0, the feature b is considered critical relative to B, with a larger value indicating a greater degree of criticality.

B. Algorithm Design and Analysis

Based on the multi-granularity reduction guarantee in Section IV-A, a feature selection considering S2-Label learning and multi-granularity zentropy uncertainty measure is presented to achieve the goal described in Definition 10. The number of selected features is determined automatically according to the two conditions specified in this definition. The algorithm consists of three key steps: (1) inner critical feature analysis, (2) outer important feature analysis, and (3) redundant feature deletion. Step I identifies the inner critical features using (20). In Step II, the outer critical features are sequentially chosen relative to the previously selected inner ones. Finally, Step III involves deleting redundant features to ensure that only the essential features are retained. Algorithm 2 shows the entire feature selection process of HiDW S. In step I, the time complexity is O(n1m +(n2 + n 2)sm). Additionally, to compute MZ A(O ), it must calculate the similarity between n1 objects in OL and n 2 objects in OU sub under m features. Therefore, the time complexity of multi-granularity zentropy computation is O((n1 + n 2)2 m). Similarly, the time complexity of calculating the inner critical feature is also O((n1 + n 2)2 m). In step II, suppose l0 fea tures are selected initially, the time complexity of step II is O( l h=l0 ((n1 + n 2)2(h + 1)(m − h)) when the total number of features after selection is l. Finally, the time complexity of feature reduction in step III is O((n1 + n 2)2(h − 1)h), where h is the number of final selected features. Thus, the overall time complexity of this algorithm is O((n1 + n 2)2 m2).

C. Overall Procedure

In this subsection, we summarize the overall procedure of multi-granularity zentropy modeling for HiDWS feature selec tion in Fig. 4, which consists of three main phases:

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 9 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4595

TABLE II CLASSIFICATION ACCURACY OF DIFFERENT LABEL LEARNING METHODS UNDER DIFFERENT PROPORTIONS OF MISSING LABELS

TABLE III AVERAGE COMPUTATIONAL TIME (SECONDS) AND SELECTED FEATURE NUMBER UNDER THREE MISSING LABEL PROPORTIONS

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 10 -->

4596 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

Fig. 6. t-SNE visualization of compared methods on the Leuk dataset indcued by the first classifier and missing label proportion.

Fig. 7. t-SNE visualization of compared methods on the Thyr dataset indcued by the first classifier and missing label proportion.

 Phase 1. Strategic soft label learning based on feature space: To mitigate the negative impact of “unfriendly” samples, compatible unlabeled data OU sub are first selected based on distributional proximity to labeled instances. Subsequently, soft labels L˜n ×s are assigned by integrating class similarity and separability, enabling more accurate modeling of HiDWS data and laying the foundation for the subsequent phase.  Phase 2. Multi-granularity zentropy modeling for partialed label decision system: In this phase, an explainable frame work is constructed based on binary granulation, which hi erarchically evolves from label granules G1 i (L) to decision granules G2 ij (Yj ) and finally to object granules G3 ijw(xw). This design captures information dynamics across multiple granular levels, enhancing interpretability and robustness.  Phase 3. Feature selection via multi-granularity zentropy: A Ze-MGM method based on the multi-granularity zen tropy measure is developed for HiDWS data. Guided by the principle of maximizing information preservation, we define inner and outer criticality measures to identify infor mative features. The final subset is determined to retain the essential information content while reducing redundancy. V. EXPERIMENT ANALYSIS

Numerical experiments were conducted to demonstrate the effectiveness and robustness of proposed method for seme supervised learning in partial decision systems. All the ex periments were performed on a computer with OS: Microsoft WIN10; Processor: Intel Core i7-6800 K CPU @ 3.4 GHz× 12; Memory: 62.7 GB; Programming language: MATLAB 2020a.

A. General Setting

This subsection mainly outlines the general experimental settings, including the datasets utilized, the selected baseline methods for comparison, and the experimental designs em ployed for comparative analysis. 1) Datasets: To evaluate the performance of the proposed method, sixteen benchmark datasets from the UCI repository and a public website were selected, whose detailed information is shown in Table I. To ensure consistency and comparability, all datasets were normalized using the min-max scaling method, defined as follows:

aj (xi)= aj (xi) − min(V (aj )) max(V (aj )) − min(V (aj )) , ∀aj ∈A (22)

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 11 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4597

TABLE IV CLASSIFICATION ACCURACY OF COMPARED FEATURE SELECTION METHODS UNDER UNDER 20% MISSING LABEL PROPORTION

where aj (xi) is the specific value of xi with respect to condi tional feature aj ∈A, the max(V (aj )) and min(V (aj )) are the maximum and minimum values across all objects in the datasets under feature aj , respectively. 2) Baselines: To enhance the reliability and comprehen siveness of the experimental comparisons for the proposed method, we evaluate its performance in both label learning and feature selection scenarios. Specifically, two baseline label learning approaches, including classification uncertainty based on KNN granules (CUK) \[26\] and the fuzzy decision classi fication (FDC) \[42\], are utilized to benchmark the proposed strategic label learning framework detailed in Algorithm 1. Additionally, seven representative feature selection methods, including fast sparse discriminative K-means for feature se lection (FSDK) \[49\], semi-supervised feature selection based on the generalized uncorrelated constraint (SFS) \[21\], infi nite feature selection based on graph theory (Inf-FS) \[28\], semi-supervised feature selection with relevance and redun dancy criteria based on Pearson’s correlation (RRPC) \[22\], hessian-based semi-supervised feature selection method based on generalized ucorrelated constraint (HSFSGU) \[20\], feature selection based on conditional neighborhood combination en tropy (FScNCE) \[34\], sparse principal component analysis for feature selection (SPCA) \[50\], feature selection by using fuzzy rough combinatorial entropy on consistency optimal scale (Ms FSVE) \[38\], and feature selection based on zentropy measure (FSZE) \[44\], are employed to validate the effectiveness of the multi-granularity zentropy measure for feature evaluation. 3) Experimental Designs: In all experiments, two widely used classifiers, including K-nearest neighbor (KNN, K =3) and decision tree (DT, Gini index), are employed as baseline models to evaluate the classification performance of the feature selection methods under investigation. For convenience, we refer to them as C1 and C2, respectively. To ensure a fair comparison, a ten-fold cross-validation procedure is adopted. Notably, the parameter δ plays a critical role, as it directly influences the con struction of neighborhood granules, thereby affecting the feature selection process. To examine its impact comprehensively, δ is varied from 0 to 1 with increments of 0.05. Other parame ter settings for the compared methods are configured accord ing to their respective references to maintain consistency and reproducibility. In addition, to further demonstrate the effective ness of the proposed S2-label learning approach, datasets with missing label ratios from 10% to 90% (in 10% increments) are generated by randomly removing a proportion of labels, where each ratio denotes the percentage of missing labels in the dataset.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 12 -->

4598 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

TABLE V CLASSIFICATION ACCURACY OF COMPARED FEATURE SELECTION METHODS UNDER UNDER 40% MISSING LABEL PROPORTION

B. Strategic Label Learning Comparison

To demonstrate the effectiveness of the proposed strategic label learning method, we compare its performance against two baseline approaches, CUK and FDC, under varying proportions of missing labels ranging from 10% to 90%. The classification accuracies of all three methods are summarized in Table II. In this table, Ave ± St denotes the average performance across the nine missing label proportions, with the best results highlighted in bold. As shown in the table, the proposed S2-Label achieves superior classification accuracy in most scenarios. Specifically, it outperforms the baseline methods on 12, 11, 11, 11, 11, 11, 14, 13, and 15 datasets under nine different missing label proportions, respectively. Notably, the performance of S2-Label improves as the proportion of missing labels increases. This enhancement can be attributed to S2-Label’s ability to consider the overall distribution of each decision class and strategically exclude unfavorable samples during label learning compared with FDC and CUK. Additionally, S2-Label achieves the highest average values on 13 occasions across 16 datasets. These results collectively validate the effectiveness of S2-Label in addressing label learning challenges. A more vivid comparison of some datasets is presented in Fig. 5. Under different proportions of missing labels, the S2-Label curve consistently outperforms the other two methods in most scenarios, particularly on the D5, D10, and D12 datasets. Additionally, the S2-Label bar in this figure is higher than the other methods in most cases, further reinforcing its effectiveness in label learning.

C. Performance Comparison and Analysis

This subsection presents a comparative analysis of the feature selection performance of nine methods across three missing label proportions: 20%, 40%, and 60%. The evaluation metrics include the number of selected features, computational time, and classification accuracy on four adopted classifiers. 1) Selected Feature Number: The number of selected fea tures under different missing label proportions is recorded in Table III, where the reported values represent the average num ber of selected features across four adopted classifiers for each method. For a fair comparison, the number of selected features for ranking-based methods is consistent with that of the proposed Ze-MGM method.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 13 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4599

TABLE VI CLASSIFICATION ACCURACY OF COMPARED FEATURE SELECTION METHODS UNDER 60% MISSING LABEL PROPORTION

TABLE VII BASIC DESCRIPTION OF FOUR LONG-TAILED DATASETS

At a 20% missing label proportion, the SFS, Inf-FS, RRPC, FScNCE, FSZE, and Ze-MGM methods achieve the minimum number of selected features on 1, 9, 1, 4, 2 and 1 datasets, respectively. As shown in this table, when the missing label proportion increases to 40%, the Inf-FS, FScNCE, and FSZE achieve the minimum feature number on 10, 4, and 2 datasets out of the total 16 datasets. Similarly, under a 60% missing label pro portion, these four methods including Inf-FS, SPCA, FScNCE, and FSZE select the fewest features on 7, 2, 5, and 2 datasets, respectively. It is worth noting that FScNCE occasionally selects only a single dominant feature, which may be insufficient for reliable classification. In contrast, Inf-FS exhibits instability in feature selection: a large number of features on datasets D4, D5, and D6, but only one on D9. Such inconsistency may lead to degraded classification performance. In addition, Ze-MGM consistently yields a lower average number of selected features across all datasets and missing label proportions compared to the other competing methods. This observation demonstrates the effectiveness of Ze-MGM in identifying the most informative features, particularly under challenging conditions with incom plete supervision. Moreover, the t-SNE \[51\] method is adopted to visualize the feature space induced by different methods. Considering the space limitation, the Leuk and Thyr are two examples in Figs. 6 and 7. As illustrated, the Ze-MGM method yields feature spaces with reduced class overlap compared to other methods, demonstrating the superior discriminative capability achieved through the multi-granularity uncertainty framework. 2) Computational Time: The computational time of the com pared methods under three different missing label proportions is reported in Table III. Overall, the proposed Ze-MGM method demonstrates superior efficiency in the feature selection process compared to several baselines. Specifically, at 20% missing label proportion, Ze-MGM achieves competitive efficiency, out performing methods such as SFS, HSFSGU, and MsFSVE in most cases. Notably, compared with FSZE, which also leverages

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 14 -->

4600 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

TABLE VIII CLASSIFICATION PERFORMANCE OF COMPARED METHODS ON FOUR LONG-TAILED DATASETS UNDER DIFFERENT MISSING LABEL PROPORTIONS

multi-granularity information, Ze-MGM shows a computational advantage in most cases, as it avoids the complexity induced by rough approximation mechanisms. At 40% and 60% missing proportions, Ze-MGM continues to show lower computational time than the other three methods (i.e., SFS, HSFSGU, and MsFSVE) and four methods (i.e., SFS, SPCA, HSFSGU, and MsFSVE), maintaining its effi ciency advantage. Interestingly, as the missing label proportion increases, the computational time of supervised methods such as FScNCE, MsFSVE, and FSZE tends to decrease. This is be cause these methods rely solely on labeled data, which becomes sparser under higher missingness, thereby reducing their time complexity. Moreover, the time gap between FSZE and Ze-MGM narrows as the missing label proportion increases. This trend further high lights the effectiveness of the proposed explainability-driven multi-granularity construction. Compared to traditional multi granularity modeling based on rough approximation, Ze-MGM alleviates the associated computational complexity, as discussed in Section II-C, and provides a more scalable solution for feature selection under incomplete supervision. 3) Classification Accuracy: To evaluate the classification performance of the compared methods in partially labeled deci sion systems, this subsection analyzes the classification accuracy under different missing label proportions. The detailed results are presented in TablesIV–VI, where the best-performing results are highlighted in bold. Classification accuracy is measured across four adopted clas sifiers at three levels of missing label proportions (20%, 40%, and 60% ). Overall, the proposed Ze-MGM method consistently achieves superior classification performance compared to other baselines. At the 20% missing label proportion, Ze-MGM ob tains the highest classification accuracy on 14 and 14 datasets across the two classifiers, respectively. Moreover, Ze-MGM reaches the best average accuracy performance of 85.80% and 83.52%, further illustrating its excellence in classification task. Similarly, Ze-MGM maintains its performance advantage at 40% missing proportion, achieving the highest accuracy on 14 and 13 datasets for the two classifiers, respectively. The only exceptions occur on a few datasets, such as D5 and D14 on C1, and D5, D6, and D13 on C2. When the missing label proportion increases to 60%, Ze-MGM still outperforms other methods in most cases, achieving the highest accuracy on 13 and 14 datasets, respectively. Although FSDK and RRPC occasion ally yield competitive results, Ze-MGM remains consistently effective across classifiers and datasets. In addition, the average performance is presented in Fig. 8, where the average accuracy and rank of the proposed method all achieve the best results compared with others. Moreover, in comparison with the existing multi-granularity method FSZE, Ze-MGM demonstrates clear and significant improvements in classification accuracy. At 20% missing pro portion, Ze-MGM outperforms FSZE on nearly all datasets and classifiers, except D13 on C2. At 40%, Ze-MGM outperforms

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 15 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4601

Fig. 8. The average accuracy and rank of different methods on two classifiers under three missing label proportions.

Fig. 9. The Nemenyi post-hoc test results of different methods on two classifiers under three missing label proportions.

Fig. 10. Classification accuracy of Ze-MGM on KNN with λ and p.

FSZE on 16 and 15 datasets across the two classifiers, respec tively. A similar trend is observed at 60% missing proportion. Furthermore, Ze-MGM consistently achieves higher average classification accuracy than FSZE under all missing proportions, underscoring the effectiveness of the proposed multi-granularity construction in selecting informative features for classification tasks. These above results demonstrate the robustness and adaptabil ity of Ze-MGM in handling incomplete supervision scenarios and highlight its capability to enhance classification perfor mance through effective feature selection. 4) Statistical Tests: This subsection presents the statistical analysis among compared methods. The Friedman test \[52\] is first performed across different classifiers and missing propor tions. At a significance level of β =0.1, the null hypothesis, i.e., all algorithms have equivalent classification performance, is rejected when the p-value is smaller than β. The computed p-values for the compared methods under the three proportions are 1.67 × 10−9, 2.06 × 10−9, and 2.85 × 10−8 on classifier C1, and 3.62 × 10−9, 4.86 × 10−9, and 5.90 × 10−10 on C2 classifier. All p-values are substantially below the threshold, confirming the significant differences among the methods. Given this result, the Nemenyi post-hoc test \[52\] is further applied to conduct pairwise comparisons. The equality null hypothesis will be rejected when the observed rank distance exceeds the critical difference (CD) value, computed as:

CDβ = qβ  M(M + 1) 6D , (23)

where CDβ =3.1257 for M = 10, D = 16, and β =0.1. The results of the Nemenyi post-hoc test are illustrated in Fig. 9. As shown, Ze-MGM consistently ranks first across dif ferent conditions, highlighting its superior performance. Specif ically, Ze-MGM shows statistically significant improvements over 7 and 7 methods on the two classifiers under the 20% level; 8 and 8 methods under the 40% level; and 9 and 7 methods under the 60% level. These findings further validate the effec tiveness of Ze-MGM in enhancing classification performance under incomplete supervision.

D. Comparison Evaluation on Long-Tailed Datasets

To further illustrate the generality of the proposed method in long-tailed situations, four datasets from the KEEL Data-Mining Software Tool are employed to make comparisons, where the detailed information is summarized in Table VII. As shown in Table VIII, the proposed Ze-MGM achieves the highest classification accuracy in most cases, except for LD3 on the C1 classifier at 20% and 40% proportions and the C2 classifier at 60% proportion. Moreover, the average

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 16 -->

4602 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

TABLE IX CLASSIFICATION ACCURACY OF ABLATION EXPERIMENTS AND ZE-MGM

results obtained on both classifiers are significantly better than those of other methods. These results indicate that the proposed Ze-MGM maintains excellent performance even in long-tailed scenarios. Although it exhibits outstanding results, developing a specific learning mechanism to handle extreme class imbalance remains a promising direction for future work.

E. Ablation Study

To verify the effectiveness of the two core modules, the Ze-MGM without out-of-distribution removal (Ab-OOD) and Ze-MGM without multi-granularity uncertainty measure (Ab ZeM) are two ablation experiments for further validation. All the classification results are summarized in Table IX. From this table, the proposed Ze-MGM achieves superior classification performance under different missing label levels. On the two classifiers, it attains the highest accuracy 19 and 19 times under the 20% level, 17 and 18 times under the 40% level, and 17 and 19 times under the 60% level, respectively. In contrast, both Ab-OOD and Ab-ZeM achieve the best results only a few times. Furthermore, the average accuracy of Ze-MGM consistently surpasses that of the two ablated variants. These results clearly demonstrate the effectiveness of both the out-of distribution removal and multi-granularity uncertainty modules in enhancing the semi-supervised feature selection capability of the Ze-MGM method.

F. Parameter Sensitivity Analysis

This subsection investigates the impact of the parameter λ on Ze-MGM under three different missing label proportions. As discussed in Section III-B, the λ directly influences the granu larity structure, which plays a key role in the multi-granularity zentropy modeling for HiDWS data. To examine how λ affects classification performance, the classification accuracy of Ze-MGM using the KNN classifier is presented in Fig. 10, where λ denotes the granularity param eter, and p is the missing label proportion. As observed, the accuracy fluctuates with variations in λ, particularly on the D5 and D11 datasets, indicating the sensitivity of Ze-MGM to this parameter. Furthermore, the optimal value of λ induced by the best accuracy differs across various missing label proportions due to the dynamic changes in granularity structure induced by unlabeled instances. Therefore, adjusting λ appropriately is necessary to achieve optimal performance under different missing proportions.

VI. CONCLUSION

This paper develops a generalizable multi-granularity mod eling framework to address the challenges of high sensitivity and limited robustness in high-dimensional and sparsely labeled scenarios. In contrast to existing methods, the approach uniquely incorporates object compatibility for informed sample selection and enhances label learning by integrating object proximity with classification certainty. Moreover, the designed interpretable multi-granularity structure leverages zentropy modeling to accu rately capture uncertainty across various granularities. Further more, an SSFS approach tailored for partially labeled data is proposed by introducing strategic label augmentation combined with zentropy modeling. Extensive theoretical analysis and ex periments demonstrate the effectiveness of the proposed Ze MGM method compared to state-of-the-art techniques. While the proposed approach mitigates the limitations of conventional uncertainty measures that rely on fixed modeling assumptions, the computational overhead of granularity optimization war rants further study. Moreover, practical systems often encounter continuously evolving data streams and open scenarios. Hence, incorporating incremental mechanisms to handle such dynamic environments is a promising yet nontrivial direction for future work.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 17 -->

YUAN et al.: ROBUST SEMI-SUPERVISED FEATURE SELECTION WITH MULTI-GRANULARITY ZENTROPY MODELING 4603

REFERENCES

\[1\] Á. Troncoso-García, M. Martínez-Ballesteros, F. Martínez-Álvarez, and A. Troncoso, “A new metric based on association rules to assess feature attribution explainability techniques for time series forecasting,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 5, pp. 4140–4155, May 2025. \[2\] Y. Yang, N. Jiang, Y. Xu, and D.-C. Zhan, “Robust semi-supervised learning by wisely leveraging open-set data,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 12, pp. 8334–8347, Dec. 2024. \[3\] W. Li, B. Yang, W. Pedrycz, C. Zhang, and T. Zhan, “Adaptive hyper box granulation with justifiable granularity for feature selection,” IEEE Trans. Knowl. Data Eng., vol. 37, no. 12, pp. 6847–6862, Dec. 2025, doi: 10.1109/TKDE.2025.3617583. \[4\] S. Niu et al., “OwMatch: Conditional self-labeling with consistency for open-world semi-supervised learning,” in Proc. Neural Inf. Process. Syst., 2024, vol. 37, pp. 99836–99866. \[5\] H. Nguyen, D. Cheng, X. Wang, Y. Shi, and B. Wen, “Data-efficient deep learning for printed circuit board defect detection using X-ray im ages,” IEEE Trans. Instrum. Meas., vol. 74, 2025, Art. no. 3538614, doi: 10.1109/TIM.2025.3529089. \[6\] X. Liang, Y. Qian, Q. Guo, H. Cheng, and J. Liang, “AF: An association based fusion method for multi-modal classification,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 44, no. 12, pp. 9236–9254, Dec. 2022. \[7\] Y. Yoshikawa and T. Iwata, “Gaussian process regression with interpretable sample-wise feature weights,” IEEE Trans. Neural Netw. Learn. Syst., vol. 34, no. 9, pp. 5789–5803, Sep. 2023. \[8\] D. Guo et al., “Concept-cognitive learning survey: Mining and fusing knowledge from data,” Inf. Fusion, vol. 109, 2024, Art. no. 102426. \[9\] H. Saadatmand and M.-R. Akbarzadeh-T, “Many-objective Jaccard-based evolutionary feature selection for high-dimensional imbalanced data clas sification,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 12, pp. 8820–8835, Dec. 2024. \[10\] P. Hao, K. Liu, and W. Gao, “Double-layer hybrid-label identification feature selection for multi-view multi-label learning,” in Proc. AAAI Conf. Artif. Intell., 2024, vol. 38, no. 11, pp. 12295–12303. \[11\] Z. Xiao et al., “CapMatch: Semi-supervised contrastive transformer cap sule with feature-based knowledge distillation for human activity recogni tion,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 2, pp. 2690–2704, Feb. 2025. \[12\] P. Mallapragada, R. Jin, A. Jain, and Y. Liu, “SemiBoost: Boosting for semi-supervised learning,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 31, no. 11, pp. 2000–2014, Nov. 2009. \[13\] F. Nie, L. Tian, R. Wang, and X. Li, “Multiview semi-supervised learning model for image classification,” IEEE Trans. Knowl. Data Eng., vol. 32, no. 12, pp. 2389–2400, Dec. 2020. \[14\] T. Yin et al., “A robust multilabel feature selection approach based on graph structure considering fuzzy dependency and feature interaction,” IEEE Trans. Fuzzy Syst., vol. 31, no. 12, pp. 4516–4528, Dec. 2023. \[15\] G. Li, Z. Yu, K. Yang, C. L. P. Chen, and X. Li, “Ensemble-enhanced semi-supervised learning with optimized graph construction for high dimensional data,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 2, pp. 1103–1119, Feb. 2025. \[16\] R. Sheikhpour et al., “Sparse feature selection using hypergraph Laplacian based semi-supervised discriminant analysis,” Pattern Recognit., vol. 157, 2025, Art. no. 110882. \[17\] R. Xu, D. Wu, and X. Luo, “Recursion-and-fuzziness reinforced online sparse streaming feature selection,” IEEE Trans. Fuzzy Syst., vol. 33, no. 8, pp. 2574–2586, Aug. 2025, doi: 10.1109/TFUZZ.2025.3569272. \[18\] B. Jiang et al., “Semi-supervised multiview feature selection with adaptive graph learning,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 3, pp. 3615–3629, Mar. 2024. \[19\] C. Sevilla-Salcedo, V. Gómez-Verdejo, and P. Olmos, “Sparse semi supervised heterogeneous interbattery Bayesian analysis,” Pattern Recog nit., vol. 120, 2021, Art. no. 108141. \[20\] R. Sheikhpour, K. Berahmand, and S. Forouzandeh, “Hessian-based semi supervised feature selection using generalized uncorrelated constraint,” Knowl.-Based Syst., vol. 269, 2023, Art. no. 110521. \[21\] X. Li, Y. Zhang, and R. Zhang, “Semisupervised feature selection via gen eralized uncorrelated constraint and manifold embedding,” IEEE Trans. Neural Netw. Learn. Syst., vol. 33, no. 9, pp. 5070–5079, Sep. 2022. \[22\] J. Xu, B. Tang, H. He, and H. Man, “Semisupervised feature selection based on relevance and redundancy criteria,” IEEE Trans. Neural Netw. Learn. Syst., vol. 28, no. 9, pp. 1974–1984, Sep. 2017. \[23\] J. Dai, Q. Hu, J. Zhang, H. Hu, and N. Zheng, “Attribute selection for partially labeled categorical data by rough set approach,” IEEE Trans. Cybern., vol. 47, no. 9, pp. 2460–2471, Sep. 2017. \[24\] X. Cao, C. Wei, Y. Ge, J. Feng, J. Zhao, and L. Jiao, “Semi-supervised hyperspectral band selection based on dynamic classifier selection,” IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 12, no. 4, pp. 1289–1298, Apr. 2019. \[25\] D. Shi, L. Zhu, J. Li, Z. Cheng, and Z. Liu, “Binary label learning for semi-supervised feature selection,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 3, pp. 2299–2312, Mar. 2023. \[26\] S. An et al., “Robust fuzzy rough approximations with kNN granules for semi-supervised feature selection,” Fuzzy Sets Syst., vol. 461, 2023, Art. no. 108476. \[27\] K. Yuan, D. Miao, H. Zhang, and W. Pedrycz, “An efficient and robust feature selection approach based on zentropy measure and neighborhood aware model,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 9, pp. 16351–16365, Sep. 2025, doi: 10.1109/TNNLS.2025.3565320. \[28\] G. Roffo, S. Melzi, U. Castellani, A. Vinciarelli, and M. Cristani, “Infi nite feature selection: A graph-based feature filtering approach,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 43, no. 12, pp. 4396–4410, Dec. 2021. \[29\] C. Hou, R. Fan, L.-L. Zeng, and D. Hu, “Adaptive feature selection with augmented attributes,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 8, pp. 9306–9324, Aug. 2023. \[30\] D. Guo et al., “M-FCCL: Memory-based concept-cognitive learning for dynamic fuzzy data classification and knowledge fusion,” Inf. Fusion, vol. 100, 2023, Art. no. 101962. \[31\] A. Mencattini, P. Casti, M. D’Orazio, G. Antonelli, J. Filippi, and E. Martinelli, “Uncertainty-based feature selection for improved adequacy of dermoscopic image classification,” IEEE Trans. Instrum. Meas., vol. 72, 2023, Art. no. 4505909. \[32\] R. Xu, D. Wu, R. Wang, and X. Luo, “A highly-accurate three-way decision-incorporated online sparse streaming features selection model,” IEEE Trans. Syst., Man, Cybern. Syst., vol. 55, no. 6, pp. 4258–4272, Jun. 2025. \[33\] Y. Li, M. Dong, and J. Hua, “Simultaneous localized feature selection and model detection for Gaussian mixtures,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 31, no. 5, pp. 953–960, May 2009. \[34\] P. Zhang, T. Li, Z. Yuan, C. Luo, K. Liu, and X. Yang, “Heterogeneous feature selection based on neighborhood combination entropy,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 3, pp. 3514–3527, Mar. 2024. \[35\] W. Xu, K. Yuan, W. Li, and W. Ding, “An emerging fuzzy feature selection method using composite entropy-based uncertainty measure and data distribution,” IEEE Trans. Emerg. Topics Comput. Intell., vol. 7, no. 1, pp. 76–88, Feb. 2023. \[36\] Q. Liu, M. Cai, and Q. Li, “Low-dimensional representation-driven TSK fuzzy system for feature selection,” IEEE Trans. Fuzzy Syst., vol. 33, no. 11, pp. 4044–4054, Nov. 2025. \[37\] D. Guo, W. Xu, Y. Qian, and W. Ding, “Fuzzy-granular cconcept cognitive learning via three-way decision: Performance evaluation on dynamic knowledge discovery,” IEEE Trans. Fuzzy Syst., vol. 32, no. 2, pp. 1409–1423, Mar. 2024. \[38\] B. Sang et al., “VCOS: Multi-scale information fusion to feature selection using fuzzy rough combination entropy,” Inf. Fusion, vol. 117, 2025, Art. no. 102901. \[39\] K. Yuan, D. Miao, W. Pedrycz, H. Zhang, and L. Hu, “Multi-granularity data analysis with zentropy uncertainty measure for efficient and robust feature selection,” IEEE Trans. Cybern., vol. 55, no. 2, pp. 740–752, Feb. 2025. \[40\] J. Xie, X. Xiang, S. Xia, L. Jiang, G. Wang, and X. Gao, “MGNR: A multi granularity neighbor relationship and its application in KNN classification and clustering methods,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 12, pp. 7956–7972, Dec. 2024. \[41\] W. Li et al., “Granular-ball regeneration clustering with principle of justifiable granularity,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 10, pp. 18173–18187, Oct. 2025. \[42\] K. Liu, T. Li, X. Yang, H. Chen, J. Wang, and Z. Deng, “SemiFREE: Semisupervised feature selection with fuzzy relevance and redun dancy,” IEEE Trans. Fuzzy Syst., vol. 31, no. 10, pp. 3384–3396, Oct. 2023. \[43\] K. Yuan, D. Miao, W. Pedrycz, W. Ding, and H. Zhang, “Ze-HFS: Zentropy-based uncertainty measure for heterogeneous feature selection and knowledge discovery,” IEEE Trans. Knowl. Data Eng., vol. 36, no. 11, pp. 7326–7339, Nov. 2024.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 18 -->

4604 IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, VOL. 48, NO. 4, APRIL 2026

\[44\] K. Yuan, D. Miao, Y. Yao, H. Zhang, and X. Zhao, “Feature selection using Zentropy-based uncertainty measure,” IEEE Trans. Fuzzy Syst., vol. 32, no. 4, pp. 2246–2260, Apr. 2024. \[45\] C. Shannon, “A mathematical theory of communication,” Bell Syst. Tech. J., vol. 27, no. 3, pp. 379–423, 1948. \[46\] Z. Liu, Y. Wang, and S. Shang, “Zentropy theory for positive and negative thermal expansion,” J. Phase Equilibria Diffusion, vol. 43, pp. 598–605, 2022. \[47\] Z. Liu, “Fundamentals on dependence of volume on pressure and tem perature,” Phys. Chem. Minerals, vol. 52, no. 3, 2025, Art. no. 3, doi: 10.1007/s00269-024-01305-5. \[48\] D. Berthelot et al., “MixMatch: A holistic approach to semi-supervised learning,” in Proc. Int. Conf. Neural Inf. Process. Syst., 2019, pp. 5049–5059. \[49\] F. Nie, Z. Ma, J. Wang, and X. Li, “Fast sparse discriminative K-means for unsupervised feature selection,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 7, pp. 9943–9957, Jul. 2024. \[50\] Z. Li, F. Nie, J. Bian, D. Wu, and X. Li, “Sparse PCA via 2,p2,p-Norm regularization for unsupervised feature selection,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 4, pp. 5322–5328, Apr. 2023. \[51\] V. Laurens and G. Hinton, “Visualizing data using t-SNE,” J. Mach. Learn. Res., vol. 9, no. 11, pp. 2579–2605, 2008. \[52\] J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” J. Mach. Learn. Res., vol. 7, pp. 1–30, 2006.

Kehua Yuan received the MSc degree from the College of Artificial Intelligence, Southwest Univer sity, Chongqing, China, in 2022. She is currently working toward the PhD degree from the School of Computer Science and Technology, Tongji Univer sity, Shanghai, China. Her current research interests include granular computing, uncertainty analysis, and machine learning. She has widely authored or coau thored on these subjects with high-level international journals, such as IEEE Transactions on Knowledge and Data Engineering, IEEE Transactions on Cyber netics, IEEE Transactions on Fuzzy Systems, and IEEE Transactions on Neural Networks and Learning Systems.

Duoqian Miao is currently a professor with the School of Computer Science and Technology with Tongji University, Shanghai, China. He has authored or coauthored more than 200 academic papers, which include prestigious journals and international con ferences. His main research interests include rough sets, soft computing, machine learning, and intelli gent systems. He is a fellow of International Rough Set Society and the director of Chinese Association for Artificial Intelligence (CAAI). He is the asso ciate editors for Information Sciences, CAAI Trans actions on Intelligence Technology, and International Journal of Approximate Reasoning. WeipingDing (Senior Member, IEEE) received the PhD degree in computer science, Nanjing University of Aeronautics and Astronautics, Nanjing, China, in 2013. From 2014 to 2015, he was a postdoctoral researcher with the Brain Research Center, National Chiao Tung University, Hsinchu, China. In 2016, he was a visiting scholar with the National University of Singapore, Singapore. From 2017 to 2018, he was a visiting professor with the University of Technology Sydney, Australia. He is currently the full professor of Nantong University. He has authored or coauthored more than 380 articles, including more than 190 IEEE Transactions papers. His 20 authored/coauthored papers have been selected as ESI Highly Cited Papers. His main research directions involve granular data mining and multimodal machine learning. He is an associate editor/area editor/editorial board member of more than 10 international prestigious journals, such asIEEE Transactions on Neural Networks and Learning Systems, IEEE Transactions on Fuzzy Systems, IEEE Transactions on Intelligent Transportation Systems, Information Fusion, Neurocomputing, andApplied Soft Computing. He was the leading guest editor of Special Issues in several prestigious journals, including IEEE Transactions on Evolutionary Computation and IEEE Transactions on Fuzzy Systems.

Witold Pedrycz (Life Fellow, IEEE) received the MSc, PhD, and DSc degrees from the Silesian Univer sity of Technology, Gliwice, Poland, in 1977, 1980, and 1984, respectively. He is currently a professor with the Department of Electrical and Computer Engineering, University of Alberta, Edmonton, AB, Canada. He is also with the Systems Research Insti tute, Polish Academy of Sciences, Warsaw, Poland, where he was elected as a foreign member in 2009. He also holds an appointment as a special professor with the School of Computer Science, University of Not tingham, Nottingham, U.K. His current research interests include computational intelligence, fuzzy modeling and granular computing, knowledge discovery and data mining, fuzzy control, pattern recognition, knowledge-based neural networks, relational computing, and software engineering. He was elected as a foreign member of the Polish Academy of Sciences in 2009. In 2012, he was elected as a fellow of the Royal Society of Canada. He was the recipient of the prestigious Norbert Wiener Award from the IEEE Systems, Man, and Cy bernetics Society in 2007, the IEEE Canada Computer Engineering Medal, the Cajastur Prize for Soft Computing from the European Centre for Soft Computing, the Killam Prize, and the Fuzzy Pioneer Award from the IEEE Computational Intelligence Society. He is also the editor-in-chief of Information Sciences, WIREs Data Mining and Knowledge Discovery, and Granular Computing.

Yiyu Yao received the BE degree in computer sci ence from Xi’an Jiaotong University, Xi’an, China, in 1983, and the MSc and PhD degrees in com puter science from the University of Regina, Regina, SK, Canada, in 1988 and 1991, respectively. He is currently a professor of computer science with the University of Regina. His research interests include three-way decision, granular computing, rough sets, formal concept analysis, information retrieval, data mining, and Web intelligence. He proposed a theory of three-way decision, a decision-theoretic rough set model, and a triarchic theory of granular computing. He has authored or coauthored more than 400 papers. He was a highly cited researcher from 2015 to 2019. He is also the associate editors for Information Sciences and International Journal of Approximate Reasoning.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:21:52 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

