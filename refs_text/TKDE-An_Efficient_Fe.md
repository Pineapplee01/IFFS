<!-- Page 1 -->

6334 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

# An Efficient Feature Selection Method Using the

# Granular-Ball Divergence-Based Fuzzy

# Rough Hypergraph

Ye Li , Lei Yang , Binbin Sang , Guoyin Wang , Senior Member, IEEE, Shuyin Xia , Senior Member, IEEE, Weihua Xu , and Jianhang Yu

Abstract—Granular-Ball Computing (GBC) is an efficient, ro bust, and highly interpretable multi-granularity representation and computation method. Nonetheless, most feature selection methods based on GBC require considerable time to calculate the significance measures of features or repeatedly generate granular balls, which limits their applicability to high-dimensional data. The graph-based feature selection effectively reduces dimensionality by exploiting feature correlations and redundancies. However, most graph-based feature selection methods are limited to a fine and sin gle granularity knowledge space. Driven by these issues, this paper first proposes the granular-ball divergence-based fuzzy rough set to characterize the uncertain information from a multi-granularity perspective. Then, the minimum discriminative criterion for con structing a hypergraph is evaluated by the approximation opera tors, and the correlations between theories are established. On this basis, the importance of features is defined as the weights of hypern odes, and the strategies of Important Retaining (IR) and Redundant Pruning (RP) are designed to select the most important feature and improve execution efficiency, respectively, which is equivalent to an iterative weighted maximum coverage problem with dynamic weight updates. Finally, a feature selection algorithm is designed to select the best feature subset. The experimental results show

Received 16 April 2025; revised 28 June 2026; accepted 20 July 2026. Date of publication 28 July 2026; date of current version 15 September 2026. This work was supported in part by the National Natural Science Foundation of China under Grant 62306054, Grant 62221005, and Grant 62306057, in part by the Science and Technology Research Program of Chongqing Municipal Education Commission under Grant KJZD-M202600504, Grant KJZD-K202400507, and Grant KJQN202500544, in part by the Nature Science Foundation Project of Chongqing Science and Technology Bureau under Grant CSTB2025NSCQ GPX1020, in part by the Chongqing Normal University Foundation Project under Grant 25XTE05, and Grant 24XLB035, and in part by the Chongqing Postgraduate Scientific Research Innovation Project under Grant CYS25396. Recommended for acceptance by J. Tang.(Corresponding authors: Binbin Sang; Guoyin Wang.) Ye Li, Lei Yang, Binbin Sang, and Guoyin Wang are with the College of Artificial Intelligence and Advanced Interdisciplinary Sciences, Chongqing Normal University, Chongqing 401331, China, and also with the Chongqing Key Laboratory of Brain-Inspired Cognitive Computing and Educational Re habilitation for Children with Special Needs, Chongqing Normal University, Chongqing 401331, China (e-mail: liyely@126.com; cqyanglei@cqnu.edu.cn; sangbinbin@cqnu.edu.cn; wanggy@cqnu.edu.cn). Shuyin Xia and Jianhang Yu are with the School of Artificial Intelligence, Chongqing University of Posts and Telecommunications, Chongqing 400065, China (e-mail: xiasy@cqupt.edu.cn; yujh@cqupt.edu.cn). Weihua Xu is with the School of Artificial Intelligence, Southwest University, Chongqing 400715, China (e-mail: chxuwh@swu.edu.cn). Code is available at https://github.com/awaw-Liyely/2026-TKDE-GBDH FS. This article has supplementary downloadable material available at https://doi.org/10.1109/TKDE.2026.3716345, provided by the authors. Digital Object Identifier 10.1109/TKDE.2026.3716345 that our algorithm achieves better classification performance and higher execution efficiency.

Index Terms—Divergence-based fuzzy rough set, feature selection, granular-ball computing, graph theory.

I. INTRODUCTION T HE size and dimensionality of data have rapidly increased with the advent of Big Data era \[1\]. In high-dimensional information space, the risk of overfitting increases, and the training efficiency of models diminishes \[2\]. Moreover, eu clidean distance is no longer a viable metric in high-dimensional information spaces, which consequently limits the applicabil ity of models that rely on euclidean distance \[3\]. Therefore, identifying important features is crucial for mining potential information and enhancing the efficiency of various models. Feature selection, as a practical approach to mitigate the curse of dimensionality, can effectively reduce the number of irrelevant and weakly related features for various tasks \[4\], \[5\]. It aims to identify the relevant and discriminative features to improve the effectiveness and efficiency of downstream tasks \[6\]. Moreover, feature selection has emerged as one of the most prominent research areas in feature engineering and has been widely ap plied in machine learning \[7\], gene expression \[8\], and outlier detection \[9\]. To meet the diverse needs of downstream tasks, numerous feature selection methods have been developed. Fuzzy Rough Set (FRS) combines the advantages of rough set \[10\] and fuzzy set \[11\]. It simulates the natural patterns in human thinking \[12\]. Following the proposal of FRS \[11\], many scholars have improved and extended it to meet the needs of various downstream tasks. For instance, Sang et al. \[13\] proposed an active antinoise fuzzy dominance rough feature selection method that employs an adaptive K-nearest neighbors strategy to enhance robustness and classification performance for monotonic classification. Yang et al. \[14\] proposed a dy namic fuzzy neighborhood rough set method, which updates ap proximations incrementally via a quantitative relation, enabling efficient knowledge discovery in interval-valued fuzzy decision systems. Wang et al. \[15\] proposed a weighted fuzzy rough set model that uses sample-to-class distance as weight to enhance feature selection. Obviously, these improvements in FRS have achieved remarkable results. However, the aforementioned stud ies are only applicable to numerical-type feature selection within

1041-4347 © 2026 IEEE. All rights reserved, including rights for text and data mining, and training of artificial intelligence and similar technologies. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 2 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6335

a single granularity knowledge space. The fuzzy knowledge granularities generated by the FRS models originate solely from the finest granularity and are limited to numerical-type data, which inherently restricts the expressive capacity of such granularities in characterizing the global features of mixed-type data. Therefore, one of the research objectives of this paper is to construct a fuzzy rough set model from a multi-granularity perspective, capable of effectively handling mixed-type data. The Granular-Ball Computing (GBC) is an efficient, robust, and highly interpretable multi-granularity representation and computation method \[16\]. Its core idea is to use Granular Balls (GBs) as the basic data units, each described by a center and a radius, to provide a multi-granularity representation of the data. After the proposal of GBC, many scholars have applied it to a variety of practical tasks \[17\], \[18\]. The number of GBs generated in the original dataset is much smaller than the number of sample points, and the number of sample points in GBs could be different \[19\]. Thus, the granular-balls space can character ize multi-granularity and coarse-granularity information spaces. Owing to its characteristics, the GBC has received significant attention in feature selection. For example, Xia et al. \[20\] intro duced GBC into Neighborhood Rough Set (NRS) and proposed a parameter-free feature selection approach based on NRS and GBC. Ji et al. \[21\] defined granular-balls by relaxing the gen eration conditions of granular balls, and proposed an extended rough sets model for feature selection. Qian et al. \[22\] converted logical labels into label distribution by exploring the similarity between the instance and granular-ball to achieve multi-label feature selection. Xia et al. \[23\] designed a novel rough set based on GBC to select features, which can handle not only continuous data but also equivalence classes for knowledge representation. There is no doubt that the aforementioned feature selection methods can better characterize complex granularity spaces. However, these methods exhibit notable limitations in the feature selection process. Within existing multi-granularity feature se lection frameworks, they need to traverse all remaining features in each round of feature selection, thereby requiring substantial computational time to evaluate feature significance measures or requiring iterative regeneration of granular balls, leading to inefficiency in handling high-dimensional data. Moreover, they generally neglect higher-order correlations among features, thereby constraining the representational capacity of the model for complex data structures. To address these limitations, one of the key research motivations of this paper is to design a feature selection strategy that accounts for higher-order correlations among features, effectively handles data of different dimension ality and sizes, and significantly improves both computational efficiency and feature selection performance. Graph theory serves as a useful tool for characterizing the correlation and redundancy among features \[24\]. Consequently, graph-based feature selection methods can utilize the informa tion of redundancy and correlation among features to improve the quality of feature subsets \[25\]. Specifically, Guan \[26\] de signed a feature selection algorithm that transforms a decision table into a granular flow graph to evaluate feature similarity and identify core granulations for selecting relevant features. Zhang et al. \[27\] proposed a graph-based feature grouping and selection method that uses three-way mutual information to pre serve feature semantics and reduce redundancy. Wan et al. \[28\] explored the correlation and redundancy among features using entropy and proposed a novel feature grouping and selection approach based on graph theory. Although the above approaches emphasize utilizing the correlation and redundancy among fea tures to obtain high quality feature subsets, they are all restricted to a single and fine granularity knowledge space. Specifically, fine-granularity modeling relies on constructing graph structures on sample points, leading to a rapid increase in the number of edges as the sample size grows, which significantly raises the computational complexity of algorithms. The single-granularity approaches assign equal importance to every edge in the graph, making it difficult for models to naturally capture the inherent hierarchical structural information in the data, often necessitat ing reliance on external metrics for compensation. Additionally, traditional simple graphs can only describe binary relation ships and fail to effectively capture higher-order correlations among features, thereby limiting the expressive power and operational efficiency of models. Although Chen et al. \[29\] attempted to model higher-order correlations using hypergraphs, their method still adopts a fine and single granularity approach and relies on a degree matrix-based construction, resulting in suboptimal computational efficiency and feature selection performance. To address these limitations, this paper aims to develop an efficient and effective multi-granularity hypergraph feature selection method. In view of the above analysis and investigation, this pa per develops an efficient Feature Selection method using the Granular-Ball Divergence-based fuzzy rough Hypergraph (i.e., GBDH-FS). The method is not only able to characterize complex granularity spaces but also considers the higher-order correla tions among features. The main contributions of this study can be summarized as follows. 1) To address the limitations of traditional FRS, the Granular Ball Divergence-based Fuzzy Rough Set (GBD-FRS) model is proposed, which characterizes uncertain infor mation in mixed data from a multi-granularity perspective. The properties of metrics based on GBD-FRS are proven. 2) Considering the correlation and redundancy among fea tures, the minimum discriminative criterion is defined, and a hypergraph generation method based on divergence met rics is proposed. The theoretical foundation of hypergraph theory and GBD-FRS is established. The weight property of the Granular-Ball Divergence-based fuzzy rough Hy pergraph (GBDH) is utilized to define the importance of features. 3) The feature selection problem on the hypergraph is formu lated as an iterative weighted maximum coverage problem with dynamic weight updates, and a novel pruning strategy is adopted in feature selection to prune redundant hyper edges and irrelevant hypernodes, enabling the method to adapt to data with different dimensionality and sizes. The convergence of the feature selection algorithm is proven. 4) Many experiments are conducted, and the experimental results demonstrate that the proposed feature selection algorithm not only has better performance but also has good efficiency. Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 3 -->

6336 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

TABLE I THE MAIN NOTATIONS USED IN THIS PAPER

The rest of this paper is organized as follows. Section II reviews the basic theory related to the divergence-based fuzzy rough set and GBC. The details of GBDH-FS are shown in Section III. Experimental results and analysis are reported in Section IV. Conclusions are given in Section V.

II. PRELIMINARIES

Some related knowledge about divergence-based fuzzy rough set \[30\], \[29\] and GBC \[31\] will be presented in Sections II-B and II-C, respectively.

A. Notations

The main notations used in the paper are summarized in Table I.

B. Divergence-Based Fuzzy Rough Set (Div-FRS)

A decision system is defined as a quadruple DS = U, F ∪ D, V , where U = {xi}n i=1 is a nonempty finite set of samples, F = {fr}k r=1 is a nonempty finite set of conditional features, D/∈ F is a nominal decision feature, and V = VF ∪ VD is the

value domain, with VF = k r=1 Vfr where Vfr = {v(xi,fr) | xi ∈ U}, and VD = {dl}T l=1. The mapping v : U × (F ∪ D) → V satisfies v(xi,fr) ∈ Vfr and v(xi,D) ∈ VD. The partition induced by D is U/D = {Dl}T l=1, where Dl = {xi ∈ U | v(xi,D)= dl}, satisfying T l=1 Dl = U and Dl ∩ Dl = ∅ for l 	= l  . Dl(xi) is the membership degree of sample xi in Dl, where Dl(xi)=1 if v(xi,D)= dl, and Dl(xi)=0 otherwise. In Pawlak rough set model, sample relationships are defined by equivalence classes, forming a strict binary equivalence (1 for identical, 0 for distinct). In contrast, fuzzy rough sets model the continuity of numerical attributes, which classical equivalence relations inadequately represent. Thus, the binary 0, 1 relation is extended to a continuous fuzzy relation on \[0, 1\] to measure sample similarity (or dissimilarity). The divergence-based fuzzy relation between samples is defined as follows. Definition 1 (\[29\]): For any xi, xj ∈ U, the divergence-based fuzzy relation between xi and xj under fr is defined as

δfr (xi,xj )= |v(xi,fr) − v(xj ,fr)|. (1)

Based on (1), ∀P ⊆ F, δP (xi,xj )= max fr∈P δfr (xi,xj ) indi

cates the maximum degree of difference between xi and xj under P. The fuzzy knowledge granularity about xi induced by δP can be denoted as

\[xi\]δP = {δP (xi,x1),δP (xi,x2),...,δP (xi,xn)} , (2)

Since the fuzzy knowledge granularities in (2) are all derived from a uniform, pairwise (i.e., |xi| = |xj |) divergence-based fuzzy relation between individual (i.e., |xi| =1) samples, the knowledge space constructed from these granularities is inher ently fine-granularity and single-granularity. Definition 2 (\[29\]): For any P ⊆ F, the divergence-based fuzzy lower and upper approximations of the Dl under P are defined, respectively, as follows

δP Dl(xi)= inf xj∈U max{δP (xi,xj ),Dl(xj )}, (3)

δP Dl(xi)= sup xj∈U min{1 − δP (xi,xj ),Dl(xj )}. (4)

In traditional FRS,Rfr (xi,xj )=1 −|v(xi,fr) − v(xj ,fr)| represents the similarity between xi and xj on fr. Hence, the divergence δfr (xi,xj ) can naturally replace 1 − Rfr (xi,xj ). This divergence-based relation avoids repetitive computations during graph construction by relying on the discrimination be tween samples. However, Div-FRS is limited to numerical data mining within a fine and single granularity knowledge space. For more complex tasks, a multi-granularity Div-FRS model for mixed data must be developed.

C. Granular-Ball Computing

Granularity refers to data representation based on inter-data relationships (e.g., fuzzy knowledge granularity) \[12\]. Human cognition exhibits large-scale priority, meaning the world is perceived through coarse-granularity and multi-granularity per spectives. When processing complex information, our cognitive system first captures global structures (i.e., coarse-granularity) while simultaneously handling features across different granu larity (i.e., multi-granularity) levels \[32\]. To make the granular computing models conform to the human cognition, Xia and Wang \[31\] proposed Granular-Ball Computing (GBC), which is based on granular computing. The detailed mathematical definitions of GBC are shown below. Definition 3 ( \[31\]): For any generated U˜ = {oj}m j=1 re placing U as the input, each granular ball oj = {xk}h k=1 is represented by its center cj and radius rj , defined respectively as

cj = 1 h  h

k=1 xk, (5)

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 4 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6337

Fig. 1. Process of granular-ball generation in GBC.

rj = 1 h  h

k=1 ||xk − cj ||. (6)

According to Definition 3, it is clear that the center of a granular ball can be set to the gravity of all samples in the granular ball. Moreover, because the average distance allows for clear decision boundaries, the method of calculating the radius using average distance is often used in classification tasks \[31\]. For supervised learning tasks, the label of GBs is defined as follows. Definition 4 (\[31\]): For any granular ball generated from the original sample space U, its label is defined as the majority label among the samples within that ball. Based on Definition 3 and Definition 4, the granular-ball generation is mainly influenced by the following two factors:  purity: This factor presents the lower limit of granular ball accuracy. purity(oi) means the proportion of samples which have the same label as the granular ball and are contained in it;  min \_ samples: This factor presents the lower limit of granular-ball coarseness. Obviously, min\_samples indi cates the minimum number of samples required in a gran ular ball. The GB generation process is shown in Fig. 1. It begins by ini tializing the entire dataset in space U˜ and setting the purity and min\_samples parameters to control accuracy and coarseness. Each GB is abstracted by its center and radius. GBs failing the purity or min\_samples criteria are iteratively split using the 2- means method until all GBs meet the constraints. Subsequently, the data representation is transformed from the original sample space U to the GB space U˜. The resulting structure consists of GBs containing different numbers of samples. Here, larger GBs capture global patterns, while smaller GBs delineate local details, enabling GBC to inherently model multi-granularity and coarse-granularity information within data. However, GBC does not overcome its limitations in handling high-dimensional data.

III. AN EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH

With the support of GBC and graph theory, we propose an efficient hypergraph-based feature selection method (i.e., GBDH-FS). This section is organized as follows. The GBD-FRS is presented in Section III-A. Section III-B shows the details of constructing a Granular-Ball Divergence-based fuzzy rough Hypergraph (GBDH). In Section III-C, the strategies of feature selection based on GBDH are discussed. Finally, the framework and algorithm of the proposed feature selection method are shown in III-D.

A. Granular-Ball Divergence-Based Fuzzy Rough Set

In graph-based feature selection methods, effectively describ ing the uncertain information between samples is a key step in constructing an efficient graph structure. Graphs that can ef fectively represent uncertain information in a multi-granularity knowledge space are usually more likely to select excellent feature subsets. In this subsection, we propose a granular-ball Div-FRS to characterize the uncertain information among sam ples. The traditional Div-FRS characterizes the uncertain informa tion between samples using divergence for numerical data from a single granularity perspective, making it less adaptable and generalizable in complex multi-granularity knowledge spaces. Therefore, to account for the diversity and complexity of data distribution, we propose a granular-ball Div-FRS for mixed data from a multi-granularity perspective, enhancing its capability to represent information among samples. First, the fuzzy relation under fr is defined as follows. Definition 5: For any oi,oj ∈ U˜, fr ∈ F, the granular-ball divergence-based fuzzy relation on fr can be defined as

˜δfr (oi,oj )

= { δfr (ci,cj ), if fr ∈ F n and δfr (ci,cj ) ≥ stdfr /λ; 0, if fr ∈ F n and δfr (ci,cj ) < stdfr /λ; 1, if fr ∈ Fc and v(ci,fr) 	= v(cj ,fr); 0, if fr ∈ Fc and v(ci,fr)= v(cj ,fr), (7)

where stdfr is the standard deviation on fr, and λ is used to regulate the size of the fuzzy neighborhood of samples. F n and Fc represent the numerical type and categorical type feature set, respectively. Definition 5 enables mixed data modeling in GBD-FRS by handling numerical and categorical features distinctly. For nu merical features, the standard deviation stdfr measures data dispersion. A fuzzy relation is considered valid only if the divergence δfr (ci,cj ) exceeds the threshold stdfr /λ, thereby avoiding bias due to different units or absolute magnitudes. For categorical features, the relation is binary based on whether two samples have the same value. Then, the fuzzy knowledge granularity under P is defined as follows. Definition 6: For any P ⊆ F, oi ∈ U˜, the granular-ball divergence-based fuzzy knowledge granularity can be defined as \[oi\] δ ˜P =  ˜δP (oi,o1), ˜δP (oi,o2),..., ˜δP (oi,om) , (8)

where ˜δP (oi,oj )= max fr∈P ˜δfr (oi,oj ).

From Definition 6, fuzzy knowledge granularity corresponds to the set of the GB fuzzy relations. Since each GB in U˜ contains multiple samples (i.e., |oi| > 1), and the num ber of samples varies across different granular balls (i.e.,

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 5 -->

6338 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

|oi| 	= |oj | in general), the constructed knowledge space is multi-granularity and coarse-granularity. The fuzzy relation un der P takes the maximum value to ensure monotonicity in subsequent metrics and to strengthen hyperedge constraints, thereby preserving highly discriminative features. Finally, the definition of approximations in GBD-FRS is introduced as follows. Definition 7: For any P ⊆ F, oi ∈ Dl, the granular-ball divergence-based fuzzy lower and upper approximations under P can be defined as

˜δP Dl(oi)= inf oj∈U˜ max{˜δP (oi,oj ),Dl(oj )}, (9)

˜δP Dl(oi)= sup

oj∈U˜ min{1 − ˜δP (oi,oj ),Dl(oj )}. (10)

In Definition 7, the lower approximation characterizes the deterministic association between objects and decision classes by evaluating the influence of heterogeneous GBs on classification. A larger lower approximation value indicates that heterogeneous GBs are more distinctly discriminative on the feature subset, implying higher certainty of objects belonging to that decision class and stronger discriminative capability of the feature subset for classification. To establish the theoretical connection between GBD-FRS and subsequent stages, several theoretical properties are proposed as follows. Property 1: For any P ⊆ F, oi ∈ U˜, D is a crisp deci sion set, HNNP (oi) is the nearest sample of oi under the P among samples from different classes. The following properties hold. 1) Reflexivity and Symmetry: For any oi,oj ∈ U, ˜ ˜δP (oi,oj )= ˜δP (oj ,oi), and ˜δP (oi,oi) = 0; 2) Boundedness of ˜δP Dl(oi): For any oi ∈ U˜, oi ∈ Dl ˜δP Dl(oi) ∈ \[0, 1\];

3) Monotonicity of ˜δP Dl(oi): For any λ1 ≤ λ2, ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi). Proof: The properties are proved as follows. 1) It is easy to prove according to Definition 5. 2) From Definition 5, ˜δfr (oi,oj ) ∈ \[0, 1\] ⇒ ˜δP (oi,oj ) ∈ \[0, 1\]. ∀oj ∈ Dl, and ∀ok ∈/ Dl, ˜δP Dl(oi)= inf{ inf oj∈Dl max{˜δP (oi,oj ), 1}, inf ok∈/Dl max{˜δP (oi,ok), 0}} = inf ok∈/Dl {˜δP (oi,ok)}. Thus, ˜δP Dl(oi) ∈ \[0, 1\]

3) According to the proof of boundedness, ˜δP Dl(oi)= inf ok∈/Dl {˜δP (oi,ok)}= ˜δP (oi,HNNP (oi)). For λ1 ≤ λ2,

\[oi\] λ1 δ ˜P ⊆\[oi\] λ2 δ ˜P ⇒ ˜δP (oi,HNNλ1 P (oi))≤ ˜δP (oi,HNNλ2 P (oi)). Thus, ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi). As demonstrated in Property 1, the reflexivity and symmetry of granular-ball divergence-based fuzzy relation satisfy the well defined form of fuzzy relation required in \[29\]. The remaining properties confirm that the lower approximation is defined by the nearest heterogeneous GB. Its value directly indicates clas sification certainty, where a larger value corresponds to a clearer separation from heterogeneous classes. B. The Construction of Granular-Ball Divergence-Based Fuzzy Rough Hypergraph

While GBC endows FRS with multi-granularity representa tional capability, it can neither construct higher-order correla tions among features nor process high-dimensional data. Hyper graph theory, as an extension of graph theory, provides greater flexibility for representing more complex relational structures, thereby offering a theoretical tool for exploring higher-order correlations among features. To address these limitations, we adopt hypergraph to model higher-order feature correlations. First, in feature selection tasks, it is natural to define the hypernodes as the conditional features of the decision system. Definition 8: For any DS = U,F ˜ ∪ D, V , the hypernodes V of a generated GBDH H can be defined as

V = {fr|fr ∈ F}. (11)

Then, we aim to select the features that are most discriminative relative to the decision classification as the final feature subset. Therefore, the minimum discriminative standard should be dis cussed when designing a criterion for connecting hypernodes. For the same hyperedge E(i,j), when it reflects a more compact and essential relationship, the number of hypernodes it contains becomes smaller, as these hypernodes are replaced by fewer ones\[33\],\[34\]. Correspondingly, the fuzzy lower approximation exhibits larger values when features demonstrate higher discrim inative power, as it is farther from GBs of different classes. Based on the logical connection between these two theories, we propose to construct hypergraphs using the fuzzy lower approximation, thereby integrating feature discrimination into hyperedge formation to capture key structural patterns in data. Building on this analysis, the hyperedge construction method based on the minimum discriminative standard can be defined as follows. Definition 9: For any oi,oj ∈ U˜, and v(oi,D) 	= v(oj ,D), the hyperedge for each GB pair (oi,oj ) can be defined as

E(i,j) = {fr|˜δfr (oi,oj ) ≥ ˜δF Dl(oi),fr ∈ F}. (12)

The hyperedge connection criterion defined in Definition 9 ensures that when the fuzzy lower approximation increases, the number of hypernodes within the corresponding hyperedge does not increase. The definition of the hyperedge set and the properties of hyperedges are formalized as follows. Definition 10: For any DS = U,F ˜ ∪ D, V , the hyperedge set E of a GBDH H can be defined as

E = {E(i,j)|E(i,j) 	= ∅,oi ∈ U,o ˜ j ∈ U˜}. (13) Property 2. Monotonicity of |E(i,j)|: For any λ1 ≤ λ2, ˜δλ1 F Dl(oi) ≤ ˜δλ2 F Dl(oi), and |Eλ1 (i,j)|≥|Eλ2 (i,j)|, where |Eλ1 (i,j)| denotes the cardinality of Eλ1 (i,j), and k is the number of features. Proof: From Property 1, ∀λ1 ≤ λ2, we have ˜δλ1 F Dl(oi) ≤ ˜δλ2 F Dl(oi). For a given hyperedge E(i,j), ∀fr ∈ F, consider the following cases: Case 1: ˜δλ1 F Dl(oi)=0 ⇒|Eλ1 (i,j)| = k (i.e., F ⊆ Eλ1 (i,j)), ∴ |Eλ1 (i,j)|≥|Eλ2 (i,j)|. Case 2: ˜δλ1 P Dl(oi) 	=0.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 6 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6339

1) For any fr ∈ F, and ˜δλ1 fr (oi,oj ) 	= ˜δλ2 fr (oi,oj ): By Def inition 5, stdfr λ2 ≤ ˜δλ2 fr (oi,oj ) < stdfr λ1 . Hence, ˜δλ2 fr (oi,oj ) < stdfr λ1 ≤ ˜δλ1 F Dl(oi) ≤ ˜δλ2 F Dl(oi). By Definition 9, |Eλ2 (i,j)| is monotonically non-increasing with respect to ˜δλ2 fr (oi,oj ), thus |Eλ1 (i,j)|≥|Eλ2 (i,j)|. 2) For any fr ∈ F, and ˜δλ1 fr (oi,oj )= ˜δλ2 fr (oi,oj ): Given ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi), by Definition 9, |Eλ (i,j)| is monotoni cally non-increasing in λ, thus |Eλ1 (i,j)|≥|Eλ2 (i,j)|. Therefore, ∀λ1 ≤ λ2, ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi), and |Eλ1 (i,j)|≥ |Eλ2 (i,j)| holds. Based on Definitions 9–10, a hyperedge is interpreted as a set of features that discriminate two GBs. Redundant features for the same GB pair are thus grouped within the same hyperedge, while synergistic features are distributed across different hyperedges. Property 2 establishes a theoretical link between hypergraph the ory and FRS theory, namely that as the granular-ball divergence based fuzzy lower approximation increases, the number of hypernodes in a hyperedge monotonically non-increases. This implies that strengthening discrimination constraints may empty some hyperedges. Consequently, hyperedges based on homoge neous GB pairs, which offer no discriminative information, and those corresponding to heterogeneous GB pairs that cannot be discriminated by any feature need not be constructed or stored. This enables sparse computation and storage, enhancing effi ciency. Unlike traditional correlation-based approaches lacking monotonicity, this divergence-based method allows subsequent feature selection to focus solely on discriminative GB pairs and provides a foundation for pruning. Finally, although hyperedges have established associations among features, they still cannot quantify feature importance for subsequent selection processes, thus failing to enable effective feature selection. For this reason, it is necessary to devise a weight allocation for a GBDH. Following from the logic inherent in the definition of hyperedges, the weight of hypernodes within a hyperedge is influenced by two factors. One is the granularity size of the GB pair represented by the hyperedge. A larger granularity size indicates that more original sample pairs can be discriminated by the features within this hyperedge. The other factor is the number of hypernodes contained in the hyperedge. Fewer hypernodes in a hyperedge imply that fewer features are capable of discriminating the corresponding GB pair, and thus these features are more irreplaceable. Thus, the strategy of weight allocation for a hypergraph can be formulated as follows. Definition 11: For any DS = U,F ˜ ∪ D, V , fr ∈ V, and E(i,j) ∈ E, the corresponding weight W(E(i,j),fr) can be repre sented as

W(E(i,j),fr) = |oi|×|oj | |E(i,j)| , if fr ∈ E(i,j); 0, if fr ∈/ E(i,j), (14)

where |·| denotes the size of oi and E(i,j), i.e., the number of samples in oi and the number of features in E(i,j), respectively. Based on Definition 11, several related properties can be derived as follows. Property 3. Monotonicity of W: For any DS = U,F ˜ ∪ D, V  , the H =(V, E,W) is the generated GBDH, W(E(i,j)) =

fr∈E(i,j) W(E(i,j),fr) is the weight of the hyperedge E(i,j) and W(E(i,j),fr) is the weight of the hypernode fr in the hyperedge E(i,j). Then, the following properties hold. 1) Monotonicity with the number of granularity: For any |oi1 |×|oj1 |≤|oi2 |×|oj2 |, W(E(i1,j1)) ≤ W(E(i2,j2));

2) Monotonicity with ˜δP Dl(oi): For any ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi), Wλ1 (E(i,j),fr) ≤ Wλ2 (E(i,j),fr). Proof: These properties can be derived from Definition 11 and Property 2. 1) It is easy to prove according to Definition 11; 2) For any ˜δλ1 P Dl(oi) ≤ ˜δλ2 P Dl(oi), |Eλ1 (i,j)|≥|Eλ2 (i,j)|. Thus, Wλ1 (E(i,j),fr) ≤ Wλ2 (E(i,j),fr). From Definition 11 and Property 3, a larger hyperedge weight indicates that more original sample pairs can be discriminated by the corresponding hyperedge, and the fewer hypernodes a hyperedge contains, the more weight each hypernode receives. This ensures that the hyperedge weight aligns with the semantics of the hyperedge while being directly tied to discriminative capability.

C. Feature Selection Based on Granular-Ball Divergence Based Fuzzy Rough Hypergraph

Although the hypergraph structure based on GBD-FRS mit igates the impact of data volume on model efficiency, existing GBC-based feature selection strategies are not well-suited for high-dimensional data. Therefore, this subsection proposes a feature selection method based on GBDH, which comprehen sively utilizes the properties of hypergraphs and higher-order correlations to achieve high efficiency across different sample sizes and feature dimensions. Constructing an efficient feature selection involves two core strategies. First, establishing a strategy to select the most impor tant feature in the H is essential. Second, it is crucial to design a pruning strategy to improve the efficiency. The feature selection problem on the hypergraph is formulated as an iterative weighted maximum coverage problem with dynamic weight updates. In terms of weight allocation, the higher the weights a feature has, the more samples the feature can discriminate. Based on this, we can utilize a modular function to define the importance of features in the current state. Definition 12: For any hypergraph Ht =(Vt, Et,Wt) in the t-th round, the modular function for any S ⊆ Vt is defined as

Wt(S)= 

E(i,j)∈Et wE(i,j) |E(i,j)|

- |S ∩ E(i,j)|, (15)

where wE(i,j) = |oi|×|oj |. Next, the strategies of important retainment and redundant pruning are introduced to select the most important feature in the t-th round and prune the hypergraph to obtainHt+1, respectively.  Important Retainment, IR: It is evident that the most important feature selected by the IR strategy in the t-th round must not only discriminate GB pairs but also ex hibit stronger discriminative capability than other features.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 7 -->

6340 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

TABLE II GRANULAR-BALL DECISION SYSTEM

This process is equivalent to selecting the feature with the maximum marginal gain in the t-th round. Therefore, the criterion for feature selection is formalized as follows. Definition 13: For any Ht =(Vt, Et,Wt), St−1 is the feature subset selected in the first t − 1 rounds, the most important feature ft in the t-th round can be selected by

arg max fr∈Vt Wt(St−1 ∪{fr}) − Wt(St−1)

s.t. Wt({fr}) > 0. (16)

 Redundant Pruning, RP: To enable the model to efficiently handle data of different dimensionality, it is necessary to correct the importance of features based on the higher-order correlations among features. After the RP strategy, redun dant hyperedges and useless hypernodes will be removed. The pruning strategy can be expressed as follows. Definition 14: For any Ht =(Vt, Et,Wt), and ft as the feature selected by IR in the t-th round, the pruning strategy

produces Ht+1 =(Vt+1, Et+1,Wt+1) as follows

Et+1 = {E(i,j) ∈ Et|ft ∈/ E(i,j)}, (17)

Vt+1 = {fr ∈ Vt|∃E(i,j) ∈ Et+1,fr ∈ E(i,j)}, (18)

where Wt+1 is updated accordingly from Et+1 and Vt+1. The strategy of RP decreases the importance of redundant features. Meanwhile, RP retains the hyperedges for synergis tic features, thereby enhancing the importance of synergistic features. By utilizing higher-order correlations among features to eliminate redundant ones, RP enables feature selection on high-dimensional data without the need to traverse all features in each iteration. The feature selection process terminates when all hyperedges have been pruned, indicating that the current feature subset can discriminate all GB pairs. Property 4. Convergence of IR and RP: For any initial H1 = (V1, E1,W1), there exists p ≤|V1| such that after p rounds of IR and RP, then Vp = ∅. Proof: Based on Definitions 13 and 14, for any t ≤ k − 1, if ∀E(i,j) ∈ Et with ft ∈ E(i,j), we have |E(i,j)| =1, then Vt \\ Vt+1 = {ft}. If ∃E(i,j) ∈ Et such that ft ∈ E(i,j) and |E(i,j)| > 1, then Vt \\ Vt+1 = {fj |∀E(i,j) ∈ Et,fj ∈ E(i,j) ⇒ ft ∈ E(i,j)}. In both cases, |Vt|−|Vt+1|≥ 1. Since |V1| = k and |Vt|≥ 0, there exists p ≤ k such that Vp = ∅. Property 4 shows that when redundancy exists among fea tures, redundant features are eliminated during the RP stage, thereby enabling feature selection on high-dimensional data. To illustrate the proposed method more clearly, a small example is shown as. Example 1: Table II is a DS after granular-ball generation based on \[31\]. In the DS, U˜ = {oi}4 i=1, F = {f1,f2,f3,f4}, D1 = {o1,o2}, and D2 = {o3,o4}. TABLE III WEIGHT ALLOCATION W

TABLE IV WEIGHT ALLOCATION W2

Let λ =0.9. According to Definition 5, the granular-ball divergence-based fuzzy relation matrices on each feature in F are calculated as:

˜δf1 = \[ 00.13 0.17 0.19 0.13 0 0 0

0.17 0 0 0

0.19 0 0 0 \]

,

˜δf2 = \[ 00.07 0 0

0.07 0 0.08 0.1

00.08 0 0

00.10 0 \]

,

˜δf3 = \[ 0 00.16 0.17 0 00.10.11 0.16 0.10 0

0.17 0.11 0 0 \]

,

˜δf4 = \[ 0 00.07 0.12

0 00.08 0.13

0.07 0.08 0 0

0.12 0.13 0 0 \]

.

According to (9), the minimum discriminative standard for each sample is calculated as ˜δF Dl = {0.17, 0.1, 0.1, 0.13}. After that, a GBDH H =(V, E), containing four hypernodes and eight hyperedges (sixteen hyperedges without applying the sparse strategy), is constructed by Definitions 9. According to Definition 11, H =(V, E) is extend to H =(V, E,W) and W is presented in Table III . Let the constructed GBDH be the initial hypergraph H1 = (V1, E1,W1) for the IR and RP process. Based on Table III

and Definition 12, the weights of each feature are calculated as W1({f1}) = 34.5, W1({f2})=5.33, W1({f3}) = 64.83, and W1({f4}) = 21.33. Based on IR strategy, the most important feature f3 is selected in final feature subset. According to Definition 14, hyperedges containing f3 and the features f2,f3 should be removed. The W2 is shown in Table IV . After repeating the above steps, it becomes evident that f4 and f1 are successively selected into the

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 8 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6341

Fig. 2. The forming process of the feature subset guided by the IR and RP strategies.

Fig. 3. Framework of GBDH-FS.

final feature subset. The complete process of forming a feature subset is presented in Fig. 2 .

D. The Framework and Algorithm

The framework of GBDH-FS is displayed in Fig. 3, and the specific implementation of proposed feature selection method is shown in Algorithm 1. The time complexity of this algorithm is analyzed as follows. Step 3 is to transform U to U˜ and its time complexity is O(|U|). Steps 4-14 are to obtain the minimum discriminative criterion, its time complexity is O(|F||U˜| 2). Steps 16-29 construct a hypergraph by initializing V and E, and allocating weight for hypernodes. According to Definition 9, only hyperedges that are both based on heterogeneous granular-ball sample pairs and possess discriminative power are computed and stored. The time complexity of Steps 16-29 is less than O(|U˜| 2 + |V||E|). Lastly,

the time complexity of feature selection based on the hypergraph (Steps 31-38) is O(k|E|), where k represents the number of final feature subset. Hence, the time complexity of Algorithm 1 is O(|U|), if |U| > |F||U˜| 2, otherwise it is O(|F||U˜| 2), which is inevitable for capturing the uncertain information of samples.

IV. EXPERIMENTAL RESULTS AND ANALYSIS

In this section, we conduct abundant experiments to evaluate our proposed GBDH-FS. Specifically, we aim to answer the following five primary research questions:  Q1: How does our proposed GBDH-FS perform compared with other feature selection algorithms?  Q2: Does our proposed GBDH-FS have an advantage in execution time compared to other feature selection algo rithms?  Q3: Does the performance of GBDH-FS have statistical significance?  Q4: How do the distinct parameter settings of GBDH-FS affect performance?  Q5: How do multi-granularity representation, divergence based fuzzy similarity relation, the method of constructing hypergraph, and feature selection strategies affect GBDH FS?

A. Experimental Data Preprocessing and Comparison Approaches

As shown in Table V, 25 datasets from UCI,1 OpenML,2 and ASU3 are used. The conditional features are normalized to \[0,1\] using the min-max method. The original feature sets were input into the respective selection algorithms to obtain feature subsets. The number of features for each dataset is listed in the ”Features” column of Table V. The GBDH-FS4 is compared with 12 feature selec tion algorithms, including FARNeM \[35\], FRDMAR \[36\], FRFS \[37\], GFAR \[29\], GBNRS5 \[20\], GBRS6 \[23\],

1UCI: http://archive.ics.uci.edu/datasets 2OpenML: https://www.openml.org/ 3ASU: https://jundongl.github.io/scikit-feature/datasets.html 4GBDH-FS: https://github.com/awaw-Liyely/2026-TKDE-GBDH-FS 5GBNRS: https://github.com/syxiaa/GBNRS 6GBRS: https://github.com/syxiaa/GBRS

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 9 -->

6342 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

Algorithm 1: GBDH-FS.

TABLE V THE BASIC INFORMATION OF DATASETS

mRMR7 \[38\], ReliefF8 \[39\], LASSO\_Unhinged (LAS SOU)9 \[40\], LASSO\_Hinged (LASSOH)10 \[41\], Inf\_FSs 11 \[25\],

and SSHT-FS12 \[42\]. In this experiment, for FARNeM, the parameter r was varied from 0.1 to 1in steps of 0.1 to select optimal features. For GBNRS and GBRS, with purity =1.0,

7mRMR: https://github.com/jundongl/scikit-feature 8ReliefF: https://github.com/EpistasisLab/scikit-rebate 9LASSOU: https://sklearn.org/1.8/api/sklearn.linear\_model.html 10LASSOH: https://sklearn.org/1.8/api/sklearn.linear\_model.html 11Inf\_FSs: https://pypi.org/project/PyIFS/ 12SSHT-FS: https://github.com/iMoonLab/SS-HT min\_samples was tuned from 2 to 20in steps of 2. The num ber of selected features for mRMR followed the configuration in \[43\]. For ReliefF, the number of nearest neighbors k was set to 10 as per the default in \[39\]. LASSO and Inf-FSs were tuned via 10-fold cross-validation on the training set of each benchmark \[25\]. SSHT-FS followed the training settings in \[42\], with an additional 2 norm on the encoder output layer’s feature weight matrix to learn feature importance. For methods that produce feature sequences, the number of selected features was automatically determined using the 1D Mean-shift proposed in \[25\]. For our proposed GBDH-FS, with purity =1.0, we tuned λ in \[0.1,1) with step 0.1 and min\_samples in \[2,20\] with step 2.

B. Classification Performance Evaluations of Algorithm GBDH-FS

1) Experimental Preparation: This experiment evaluates K Nearest Neighbor (KNN), Naive Bayes (NB), Classification and Regression Tree (CART), and Support Vector Machine (SVM) with default parameters using ten-fold cross-validation. Mean accuracy and standard deviation are reported. All categorical features are one-hot encoded before training. 2) Experimental Results and Analysis: 25 datasets in Table V are used to evaluate the classification performance of different algorithms. The mean classification accuracy and standard devi ation are shown on the left side of the “||” symbol and the number of selected features is shown on the right side in Table VI, and Tables S-1 to S-3 of the Supplementary Material. The last row labeled “Avg.” denotes the mean classification accuracy of all models computed on datasets without the “\*” marker, where “\*” indicates that the algorithm could not complete within 24 hours under that parameter setting. The best performance is highlighted in bold. Based on Table VI and Tables S-1 to S-3, the same feature selector varies in accuracy across classifiers, yet GBDH-FS consistently achieves competitive performance with 86.44%, 83.58%, 84.74%, and 88.92% on 25 datasets under four classi fiers. GBDH-FS significantly outperforms other methods, attain ing the highest average accuracy and ranking first on 18, 18, 19, and 19 datasets with KNN, NB, CART, and SVM, respectively. In contrast, GBC-based methods for high-dimensional data are often impractical due to costly iterative GB generation and importance computation. GBDH-FS overcomes these limita tions by aligning lower approximation metrics with hyperedge semantics, enabling multi-granularity representation and higher order feature correlations. Supported by IR and RP strategies, GBDH-FS selects feature subsets that consistently deliver the best classification performance across diverse datasets and clas sifiers.

C. Execution Efficiency Evaluations of Algorithm GBDH-FS

1) Experimental Preparation: To validate GBDH-FS effi ciency, we conducted three experiments. First, on the IA dataset (the largest total size), we performed incremental experiments on both features and samples, starting from a random 20% subset and increasing by 20% steps to full data, with all compared

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 10 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6343

TABLE VI COMPARISON OF CLASSIFICATION PERFORMANCE OF DIFFERENT FEATURE SELECTION ALGORITHMS ON NB (%)

TABLE VII RUNTIME COMPARISONS FOR FEATURE SUBSET SELECTION ON 11 HIGH-DIMENSIONAL AND LARGE-SCALE DATASETS (S)

algorithms using parameters that yield the best accuracy under NB. Second, we recorded the runtime for selecting optimal feature subsets on 11 high-dimensional or large-scale datasets. Finally, we tested the convergence of the IR and RP strategies. 2) Experimental Results and Analysis: Three experiments validate the efficiency of GBDH-FS from different perspectives. The incremental experiment (Fig. 4) shows that GBDH-FS maintains high execution efficiency as sample size and feature size vary, because its graph structure enables pruning and sparse storage, reducing the limitation of feature quantity, while GBC reduces the sample size, allowing GBDH-FS to maintain excellent efficiency on large-scale data. The optimal subset acquisition time experiment (Table VII) demonstrates that GBDH-FS achieves the best average performance on 11

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 11 -->

6344 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

Fig. 4. Incremental experiment.

Fig. 5. Convergence experiment.

high-dimensional or large-scale datasets and obtains more wins in execution efficiency than other compared algorithms. By formulating feature selection as an iterative weighted maximum coverage problem with dynamic weight updates under the IR and RP strategies, GBDH-FS guarantees convergence on high-dimensional data (Fig. 5). Overall, GBDH-FS exhibits superior execution efficiency over the other 12 feature selection algorithms across all experiments. Complete results are presented in the Supplementary Material.

D. Statistical Test

1) Experimental Preparation: This section statistically tests the classification performance and execution efficiency of 13 algorithms. Specifically, Friedman’s test (F-test) is used to de termine whether there are significant performance differences among all algorithms overall. Nemenyi’s post-hoc test (N-test) examines pairwise performance differences from the perspective of average rankings. Wilcoxon signed-rank test (W-test) further examines pairwise performance differences from the perspective of paired differences. 2) Experimental Results and Analysis: First, the F-test is performed at a significance level of 0.1 with the null hypothesis that “all algorithms have the same performance”. Based on the aforementioned experimental results, the values of τF on KNN, NB, CART, SVM, execution time, and incremental experiment are 9.5909, 8.8518, 8.5263, 11.2135, 21.3414, and 67.2712, respectively. According to Table S-4 of the Supplementary Material, it is obvious that the values of τF are all larger than the critical value, and the null hypothesis is rejected. Thus, the performance on effectiveness and efficiency of these algorithms is significantly different. Second, the significant differences between any two algo rithms from average rankings are shown by using the N-test. When the significance level is 0.1, the Critical Difference (CD) value on classification performance, execution time, and incre mental experiment are 3.3894, 5.1097, and 4.4171, respectively. Fig. 6 shows the Nemenyi test results, with algorithms ordered by average rank (higher accuracy and shorter time indicate better performance). Connecting lines denote no statistically signifi cant differences. GBDH-FS shows significantly better average ranking than others. The W-test is further conducted to examine the pairwise sig nificant differences between GBDH-FS and other algorithms in terms of execution efficiency and the classification performance of selected feature subsets. As shown in Fig. 7, GBDH-FS outperforms the suboptimal method in the majority of exper imental results. As presented in Fig. 8, at the significance level of α =0.1, the p-values of the W-test indicate that the feature subsets selected by GBDH-FS under various classifiers are significantly superior to those of other methods. In terms of execution efficiency, GBDH-FS also significantly outperforms other methods, except for Inf-FSs, with which no significant difference is observed. Overall, GBDH-FS achieves both high quality feature subsets and high time efficiency. More detailed results are presented in the Supplementary Material.

E. Parameter Sensitivity Analysis of GBDH-FS

1) Experimental Preparation: This section explores pa rameter sensitivity. GBDH-FS involves two parameters: 1) min\_samples ∈ \[2, 20\] with step 2, controlling GB coarseness with lower bound 2; 2) λ ∈ \[0.1, 1.0) with step 0.1, adjusting fuzzy divergence to reflect feature distribution differences. Dif ferent parameter combinations construct different hypergraphs, yielding different feature selection results. The sensitivity of both parameters is explored using the NB classifier. 2) Experimental Results and Analysis: From Fig. 9, we ob serve that different parameter combinations affect GBDH-FS differently, with accuracy fluctuating when one parameter is

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 12 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6345

Fig. 6. Comparison of seven algorithms against each other with Nemenyi test. (Accuracy ↑, Time ↓).

Fig. 7. Performance comparison between GBDH-FS and other methods. Red: GBDH-FS (win), black: GBDH-FS (lose).

Fig. 8. P-values of the Wilcoxon signed-rank test (GBDH-FS vs other methods).

Fig. 9. Average classification accuracy varies with the parameters min\_samples and λ.

fixed and the other adjusted, as seen on the IA, Isolet, and Madelon datasets. Parameter sensitivity varies across datasets, with stable performance on Mice and significant effects on Aust and Libr. Overall, GBDH-FS allows adjustment for optimal classification performance. As shown in Fig. 9, to ensure both high classification accuracy and computational efficiency, the parameter combination of λ = 0.9 and min\_samples = 18 is feasible and effective on most datasets. More complete results are presented in the Supplementary Material.

F. Ablation Experiment

1) Experimental Preparation: This subsection conducts ab lation studies to validate the effectiveness of GBDH-FS, with the experimental design summarized in Table VIII and results shown in Fig. 10. The x-axis represents the datasets for model training, and the y-axis indicates the accuracy ranking of selected feature TABLE VIII THE SCHEME OF THE ABLATION EXPERIMENT

subsets. Different colors denote different models, and the scatter point size reflects the time ranking for feature selection across datasets, with larger points indicating shorter time consumption. Asterisks indicate that no results could be obtained. 2) Experimental Results and Analysis: From Fig. 10, we ob serve that GBDH-FS outperforms single-granularity algorithms (e.g., SDH-FS) and GBPH-FS in both accuracy and efficiency, owing to its multi-granularity representation and fuzzy similarity relation. Unlike GBRH-FS, which requires correlation compu tation and breaks the monotonicity needed for sparse storage,

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 13 -->

6346 IEEE TRANSACTIONS ON KNOWLEDGE AND DATA ENGINEERING, VOL. 38, NO. 10, OCTOBER 2026

Fig. 10. Ablation experiments.

### GBDH-FS relies solely on divergence-based fuzzy relations

### semantically linked to hyperedges, enabling direct assessment of

### feature discriminability and higher accuracy. GBD-FS performs

### well on various dataset sizes but is limited on high-dimensional

### data and lacks higher-order feature correlations, resulting in

### lower accuracy. Overall, GBDH-FS achieves superior classifica

### tion accuracy across diverse datasets through multi-granularity

### metrics and hypergraph representations, while its novel feature

### selection strategies enhance computational efficiency, collec

### tively outperforming conventional single-granularity and other

### multi-granularity models.

V. CONCLUSION

### This paper develops a novel feature selection method based on

### GBC and graph theory. The method captures multi-granularity

### information while comprehensively modeling feature higher

### order correlations. Specifically, the GBD-FRS is first proposed

### to characterize uncertainty from a multi-granularity perspective,

### with its theoretical properties formally established. Building on

### this, we define a minimum discriminative criterion and design

### a hypergraph generation method, demonstrating its theoretical

### consistency with the proposed rough set framework. Further

### more, feature importance is defined using hypergraph weights,

### and a pruning strategy is introduced to ensure the algorithm

### adapts to datasets of varying dimensions while removing redun

### dant structures, with algorithm convergence proven. Finally, ex

### tensive experiments are performed, and the results demonstrate

### that GBDH-FS has better performance compared with other

### twelve popular algorithms. In future work, we will explore a

### novel method to construct hypergraphs (graphs) in unsupervised

### scenarios.

REFERENCES

\[1\] S. Tang, B. He, C. Yu, Y. Li, and K. Li, “A survey on Spark ecosystem: Big data processing infrastructure, machine learning, and applications,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 1, pp. 71–91, Jan. 2022. \[2\] C. Gong, Z. Su, P. Wang, Q. Wang, and Y. You, “A sparse reconstructive evidential K-Nearest neighbor classifier for high-dimensional data,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 6, pp. 5563–5576, Jun. 2023. \[3\] X. Chu et al., “Neighborhood rough set-based three-way clustering con sidering attribute correlations: An approach to classification of potential gout groups,” Inf. Sci., vol. 535, pp. 28–41, 2020. \[4\] S. Xia et al., “GRRS: Accurate and efficient neighborhood rough set for feature selection,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 9, pp. 9281–9294, Sep. 2023. \[5\] S. Xia et al., “An efficient and accurate rough set for feature selection, classification, and knowledge representation,” IEEE Trans. Knowl. Data Eng., vol. 35, no. 8, pp. 7724–7735, Aug. 2023. \[6\] Z. Zheng, G. An, S. Cao, D. Wu, and Q. Ruan, “Collaborative and multilevel feature selection network for action recognition,” IEEE Trans. Neural Netw. Learn. Syst., vol. 34, no. 3, pp. 1304–1318, Mar. 2023. \[7\] X. Chen, G. Yuan, F. Nie, and Z. Ming, “Semi-supervised feature selection via sparse rescaled linear square regression,” IEEE Trans. Knowl. Data Eng., vol. 32, no. 1, pp. 165–176, Jan. 2020. \[8\] L. Cui, S. Acharya, S. Mishra, Y. Pan, and J. Z. Huang, “MMCo-Clus– An evolutionary co-clustering algorithm for gene selection,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 9, pp. 4371–4384, Sep. 2022. \[9\] Z. Yuan, H. Chen, T. Li, B. Sang, and S. Wang, “Outlier detection based on fuzzy rough granules in mixed attribute data,” IEEE Trans. Cybern., vol. 52, no. 8, pp. 8399–8412, Aug. 2022. \[10\] Q. Hu, D. Yu, W. Pedrycz, and D. Chen, “Kernelized fuzzy rough sets and their applications,” IEEE Trans. Knowl. Data Eng., vol. 23, no. 11, pp. 1649–1667, Nov. 2011. \[11\] D. Dubois and H. Prade, “Rough fuzzy sets and fuzzy rough sets,” Int. J. Gen. Syst., vol. 17, pp. 191–209, 1990. \[12\] J. Yao, Athanasios V. Vasilakos, and W. Pedrycz, “Granular comput ing: Perspectives and challenges,” IEEE Trans. Cybern., vol. 43, no. 6, pp. 1977–1989, Dec. 2013. \[13\] B. Sang, W. Xu, H. Chen, and T. Li, “Active antinoise fuzzy dominance rough feature selection using adaptive K-Nearest neighbors,” IEEE Trans. Fuzzy Syst., vol. 31, no. 11, pp. 3944–3958, Nov. 2023. \[14\] L. Yang, K. Qin, B. Sang, and W. Xu, “Dynamic fuzzy neighborhood rough set approach for interval-valued information systems with fuzzy decision,” Appl. Soft Comput., vol. 111, pp. 107679, 2021. \[15\] C. Wang, C. Wang, Y. Qian, and Q. Leng, “Feature selection based on weighted fuzzy rough sets,” IEEE Trans. Fuzzy Syst., vol. 32, no. 7, pp. 4027–4037, Jul. 2024. \[16\] S. Xia, X. Dai, G. Wang, X. Gao, and E. Giem, “An efficient and adaptive granular-ball generation method in classification problem,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 4, pp. 5319–5331, Apr. 2024. \[17\] F. Dunkin, X. Li, H. Li, G. Wu, C. Hu, and S. S. Ge, “MgCNL: A sample separation approach via multi-granularity balls for fault diagnosis with the interference of noisy labels,” IEEE Trans. Automat. Sci. Eng., vol. 22, pp. 7748–7761, 2025. \[18\] J. Yang et al., “Constructing three-way decision with fuzzy granular-ball rough sets based on uncertainty invariance,” IEEE Trans. Fuzzy Syst., vol. 33, no. 6, pp. 1781–1792, Jun. 2025. \[19\] Q. Xie et al., “GBG++: A fast and stable granular ball generation method for classification,” IEEE Trans. Emerg. Topics Comput. Intell., vol. 8, no. 2, pp. 2022–2036, Apr. 2024. \[20\] S. Xia, H. Zhang,W. Li, G.Wang, E. Giem, and Z. Chen, “GBNRS: A novel rough set algorithm for fast adaptive attribute reduction in classification,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 3, pp. 1231–1242, Mar. 2022. \[21\] X. Ji, JianHua Peng, P. Zhao, and S. Yao, “Extended rough sets model based on fuzzy granular ball and its attribute reduction,” Inf. Sci., vol. 640, 2023, Art. no. 119071. \[22\] W. Qian, F. Xu, J. Qian,W. Shu, andW. Ding, “Multi-label feature selection based on rough granular-ball and label distribution,” Inf. Sci., vol. 650, 2023, Art. no. 119698. \[23\] S. Xia et al., “GBRS: A unified granular-ball learning model of pawlak rough set and neighborhood rough set,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 1, pp. 1719–1733, Jan. 2025. \[24\] Z. Chen et al., “Clustering-based feature subset selection with analy sis on the redundancy–complementarity dimension,” Comput. Commun., vol. 168, pp. 65–74, 2021. \[25\] G. Roffo, S. Melzi, U. Castellani, A. Vinciarelli, and M. Cristani, “Infinite feature selection: A graph-based feature filtering approach,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 43, no. 12, pp. 4396–4410, Dec. 2021. \[26\] S. Guan, “Granular computing for inconsistent decision table,” in Proc. IEEE Int. Conf. Granular Comput., 2013, pp. 126–131. \[27\] L. Zheng, F. Chao, N. M. Parthaláin, D. Zhang, and Q. Shen, “Feature grouping and selection: A graph-based approach,” Inf. Sci., vol. 546, pp. 1256–1272, 2021. \[28\] J. Wan, H. Chen, T. Li, B. Sang, and Z. Yuan, “Feature grouping and selection with graph theory in robust fuzzy rough approximation space,” IEEE Trans. Fuzzy Syst., vol. 31, no. 1, pp. 213–225, Jan. 2023. \[29\] J. Chen, J. Mi, and Y. Lin, “A graph approach for fuzzy-rough feature selection,” Fuzzy Sets Syst., vol. 391, pp. 96–116, 2020. \[30\] J. Jiang, X. Zhang, and J. Yang, “Double-quantitative feature selection using bidirectional three-level dependency measurements in divergence based fuzzy rough sets,” Eng. Appl. Artif. Intell., vol. 115, 2022, Art. no. 105226.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 14 -->

LI et al.: EFFICIENT FEATURE SELECTION METHOD USING THE GRANULAR-BALL DIVERGENCE-BASED FUZZY ROUGH HYPERGRAPH 6347

\[31\] S. Xia, Y. Liu, X. Ding, G. Wang, H. Yu, and Y. Luo, “Granular ball computing classifiers for efficient, scalable and robust learning,” Inf. Sci., vol. 483, pp. 136–152, 2019. \[32\] L. Chen, “Topological structure in visual perception,” Science, vol. 218, no. 4573, pp. 699–700, 1982. \[33\] Y. Feng, H. You, Z. Zhang, R. Ji, and Y. Gao, “Hypergraph neural networks, in Proc. AAAI Conf. Artif. Intell., 2019, pp. 3558–3565. \[34\] R. Sheikhpour, K. Berahmand, M. Mohammadi, and H. Khosravi, “Sparse feature selection using hypergraph laplacian-based semi-supervised dis criminant analysis,” Pattern Recognit., vol. 157, 2025, Art. no. 110882. \[35\] Q. Hu, D. Yu, and Z. Xie, “Neighborhood classifiers,” Expert Syst. Appl., vol. 34, no. 2, pp. 866–876, 2008. \[36\] D. Chen and S. Zhao, “Local reduction of decision system with fuzzy rough sets,” Fuzzy Sets Syst., vol. 161, no. 13, pp. 1871–1883, 2010. \[37\] R. Jensen and Q. Shen, “New approaches to fuzzy-rough feature selection,” IEEE Trans. Fuzzy Syst., vol. 17, no. 4, pp. 824–838, Aug. 2009. \[38\] H. Peng, F. Long, and C. Ding, “Feature selection based on mutual infor mation criteria of max-dependency, max-relevance, and min-redundancy,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 27, no. 8, pp. 1226–1238, Aug. 2005. \[39\] M. Robnik- Šikonja and I. Kononenko, “Theoretical and empirical analysis of relieff and rrelieff,” Mach. Learn., vol. 53, no. 1, pp. 23–69, 2003. \[40\] B. van Rooyen, A. Menon, and R. C. Williamson, “Learning with symmet ric label noise: The importance of being unhinged,” in Proc. Adv. Neural Inf. Process. Syst., 2015, pp. 10–18. \[41\] S. A. van de Geer, “High-dimensional generalized linear models and the lasso,” Ann. Statist., vol. 36, no. 2, pp. 614–645, 2008. \[42\] Y. Feng, S. Liu, S. Ying, S. Du, Z. Wu, and Y. Gao, “Self-supervised hypergraph training framework via structure-aware learning,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 11, pp. 10160–10176, Nov. 2025. \[43\] H. Saadatmand and M.-R. Akbarzadeh-T, “Many-objective jaccard-based evolutionary feature selection for high-dimensional imbalanced data clas sification,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 12, pp. 8820–8835, Dec. 2024.

Ye Li received the bachelor’s degree from Hu nan Agricultural University, in 2023. He is cur rently working toward the graduation degree with the College of Computer and Information Sci ence, Chongqing Normal University, Chongqing. His research interests include multi-granularity cognitive computing, feature selection and graph representation learning.

Lei Yang received the MSc degree in applied math ematics from the College of Science, Chongqing University of Technology, Chongqing, China, in 2020, and the PhD degree in mathematics from the School of Mathematics, Southwest Jiaotong Uni versity, Chengdu, China, in 2024. She is currently with the College of Computer and Information Sci ence, Chongqing Normal University, Chongqing. Her research interests include the areas of intelli gent information processing, granular computing and knowledge discovery, and multigranularity cognitive computing.

Binbin Sang received the MSc degree in operational research and cybernetics from the Chongqing Univer sity of Technology, Chongqing, China, in 2018 and the PhD degree from the Southwest Jiaotong Uni versity, Chengdu, China, in 2022. He is currently an associate professor with the College of Computer and Information Science, Chongqing Normal University. His research interests include granular computing, rough set, fuzzy set, feature selection, and incremen tal learning. Guoyin Wang (Senior Member, IEEE) received the BS, MS, and PhD degrees from Xi’an Jiaotong Uni versity, in 1992, 1994, and 1996 respectively. He was a visiting scholar with the University of North Texas and University of Regina, Canada during 1998-1999. He served as professor and vice-president with the Chongqing University of Posts and Telecommunica tions (1996-2024), where he also directed the Key Laboratory of Cyberspace Big Data Intelligent Secu rity, Ministry of Education. Since June 2024, he has been the President of Chongqing Normal University. He is also the director of the Chongqing Key Laboratory of Brain-Inspired Cogni tive Computing and Educational Rehabilitation for Children with Special Needs. He has authored more than 20 books and more than 400 research publications. His research interests cover multi-granularity cognitive computing, granular computing, machine learning, and data mining. Dr. Wang served as president of International Rough Set Society (2014-2017) and vice-president of Chinese Association for Artificial Intelligence (2014-2025). He is a vice-president of the Chinese Society for Cognitive Science (CSCS), and a supervisor of CAAI. He is a Fellow of IRSS, WIA, AAIA, CAAI and CCF.

Shuyin Xia (SeniorMember, IEEE) is a professor and doctoral supervisor. He serves as the vice president of the chongqing association for Artificial Intelligence and has been recognized as a National-Level Young Talent, Chongqing Outstanding Young Scholar, and Chongqing Talent. He is a ranks among the top 2% of the world’s top scientists. He holds the positions of vice dean of the School of Artificial Intelligence with the Chongqing University of Posts and Telecom munications. He has led several national key projects. Collaborating with Professors Wang Guoyin and Gao Xinbo, he proposed and developed the Granular-Ball Computing Theory. His research outcomes, published as first or corresponding author in top-tier artificial intelligence journals and conferences such as IEEE Transactions on Pattern Analysis and Machine Intelligence, IEEE Transactions on Knowledge and Data Engineering, IEEE Transactions on Image Processing, ICML, AAAI, IJCAI, and ICDE. His work has earned awards including the Second Prize of the National Teaching Achievement Award, First Prize of the CCF Natural Science Award, and the Wu Wenjun Artificial Intelligence Science and Technology Progress Award.

Weihua Xu received the MSc degree in mathematics from the School of Mathematics and Information Sci ences, Guangxi University, Nanning, China, in 2004, and the PhD degree in mathematics from the School of Sciences, Xi’an Jiaotong University, Xi’an, China, in 2007. He is currently a professor with the Col lege of Artificial Intelligence, Southwest University, Chongqing, China. He has published five monographs and more than 240 articles in international journals. His current research interests include granular com puting, cognitive computing, and information fusion.

Jianhang Yu received the MSc degree in applied mathematics from the College of Science, Chongqing University of Technology, Chongqing, China, in 2016, and the PhD degree in mathematics from the College of Science, Harbin Institute of Technology, Harbin, China, in 2020. He is currently a master’s supervisor with the School of Artificial Intelligence, Chongqing University of Posts and Telecommuni cations. His research interests include the areas of granular computing, multigranularity cognitive com puting, data mining and machine learning.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:09:58 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

