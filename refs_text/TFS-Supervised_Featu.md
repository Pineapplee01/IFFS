<!-- Page 1 -->

2556 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

# Supervised Feature Selection Guided by

# Granular-Ball Computing: A Two-Stage

# Geometry-Driven Framework

Huakang Xu , Jin Qian , Shaowei Yan , TingFeng Wen, and Duoqian Miao

Abstract—Feature selection is a crucial data preprocessing tech nique aimed at enhancing robustness against boundary uncertainty and complex geometric distributions and improving model inter pretability by removing irrelevant or redundant features. Most filter-based feature selection methods employ a single evaluation metric and often fail to explore the underlying geometric distri bution structure of the data, which holds significant guiding infor mation for feature selection. In view of this, this article proposes a supervised feature selection framework guided by granular-ball computing (SFS-GBC). The framework aims to identify supe rior feature subset candidates for downstream classification tasks by leveraging geometric insights derived from granular balls. Meanwhile, the proposed algorithm introduces a unique two-stage evaluation process designed to synergize coarse-grained efficiency with fine-grained geometric precision, adapting to data of vary ing dimensionality. Specifically First, granularity consistency is employed to rapidly rank all features, effectively prescreening for candidates highly relevant to the decision classes. More in novatively, the subsequent stage departs from traditional statis tical metrics by proposing a novel evaluation measure based on the geometric distribution of granular balls, combining intraclass compactness and interclass discrimination to accurately assess feature subsets within a forward search procedure. Furthermore, by adjusting a granulation parameter, the algorithm can explore the data structure from a multigranularity perspective, potentially yielding superior feature subsets. Experimental results on public benchmark datasets demonstrate the superiority and effectiveness of the proposed approach.

Index Terms—Feature selection, granular ball, granular compu ting (GrC), granularity consistency (GC), supervised learning.

Received 11 January 2026; revised 26 April 2026; accepted 19 May 2026. Date of publication 21 May 2026; date of current version 6 August 2026. This work was supported in part by the National Natural Science Foundation of China under Grant 62466017, Grant 62576251, and Grant 62376198, and in part by the Natural Science Foundation of Jiangxi Province under Grant 20232ACB202013. Recommended by Associate Editor J. M. da Costa Sousa. (Corresponding author: Jin Qian.) Huakang Xu, Jin Qian, Shaowei Yan, and TingFeng Wen are with the School of Information and Software Engineering, East China Jiaotong University, Nanchang 330013, China (e-mail: xhk0507@163.com; qjqjlqyf@163.com; yanshaowei16@163.com; 13411740687@163.com). Duoqian Miao is with the Computer Science and Technology, Tongji Univer sity, Shanghai 201804, China (e-mail: dqmiao@tongji.edu.cn). The source code of the proposed SFS-GBC is publicly available at https: //github.com/kafei7811/SFS-GBC. This article has supplementary downloadable material available at https://doi.org/10.1109/TFUZZ.2026.3695768, provided by the authors. Digital Object Identifier 10.1109/TFUZZ.2026.3695768 I. INTRODUCTION

WITH the rapid advancement of information technology, the dimensionality of data collected in various fields— such as gene expression analysis, text categorization, and image recognition—has exploded. Handling such large-scale datasets poses significant computational challenges, necessitating effi cient mechanisms like MapReduce-based ensemble strategies to manage the scale and complexity of feature spaces \[1\]. While high-dimensional data provides rich information, it inevitably introduces the “curse of dimensionality” \[2\] and increases the risk of overfitting. Moreover, real-world high-dimensional data often suffer from noise and complex nonlinear structures. Recent studies have shown that leveraging multigranularity integration, such as fuzzy autoencoders, can effectively enhance robustness against such data uncertainties \[3\]. Consequently, feature selec tion has emerged as an imperative data preprocessing technique. By identifying a subset of highly discriminative features while discarding irrelevant and redundant ones, feature selection not only alleviates computational costs, but also enhances model interpretability and generalization performance \[4\], \[5\], \[6\]. Existing feature selection algorithms can be broadly cate gorized into filter, wrapper, and embedded methods. Among these, filter methods have garnered significant attention due to their independence from downstream classifiers and compu tational efficiency. Traditional filter approaches typically rely on statistical properties (e.g., Pearson, mutual information) or point-to-point distance metrics (e.g., ReliefF, Fisher Score) to evaluate feature relevance. Similarly, fuzzy rough set (FRS)- based methods \[7\], \[8\], \[9\] utilize fuzzy dependency functions or fuzzy entropy to identify discriminative features. Despite their widespread success, most traditional metric calculations are conducted at the finest granularity (i.e., individual sam ples). This point-wise processing paradigm suffers from inherent limitations. Quantitatively, conventional relation-based feature evaluation necessitates the construction of full pairwise simi larity matrices, imposing an O(n2) computational complexity bottleneck that severely restricts scalability on high-dimensional data \[10\]. Furthermore, mathematically relying on individual sample boundaries makes these rigid point-wise approximations highly susceptible to local noise, outliers, and boundary ambi guity, often leading to unstable subset selections \[11\]. To overcome the limitations of point-based processing, granu lar computing (GrC) offers a powerful perspective by processing

1941-0034 © 2026 IEEE. All rights reserved, including rights for text and data mining, and training of artificial intelligence and similar technologies. Personal use is permitted, but republication/redistribution requires IEEE permission. See https://www.ieee.org/publications/rights/index.html for more information.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 2 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2557

information at multiple levels of abstraction. As a novel devel opment in this field, granular-ball computing (GBC) \[12\], \[13\] has been proposed to efficiently characterize data distributions using hyperspheres (granular balls) rather than individual points. Unlike rigid clustering, GBC adaptively covers the data space: large granular balls represent consistent, coarse-grained re gions, while small granular balls describe complex, fine-grained boundaries. Recently, pioneering works have successfully de veloped granular-ball neighborhood rough sets (GBNRS) \[13\] and unified GBC learning models (GBRS) \[14\] for adaptive attribute reduction. Similarly, advanced fuzzy granular ball clustering mechanisms (FCPFS) \[15\] have been proposed for multilabel data. While these existing GBC approaches effec tively utilize hyperspheres to approximate equivalence classes and accelerate computation, a critical observation remains: their ultimate feature evaluation criteria inherently revert to granu lar adaptations of traditional statistical or information-theoretic metrics—specifically, rough set dependency degrees in GBRS or fuzzy mutual information in FCPFS. Consequently, the intrinsic geometric properties of the granular manifolds are significantly underutilized in the final discriminative evaluation phase. To bridge this gap, this article proposes supervised feature selection guided by granular-ball computing (SFS-GBC): A two-stage geometry-driven framework). To the best of our knowledge, this work represents a novel attempt to fundamen tally shift the evaluation paradigm from statistical dependency to geometric manifolds. By formulating a unique two-stage eval uation mechanism, the proposed framework synergizes coarse grained ranking efficiency with fine-grained geometric preci sion. Specifically, granularity consistency (GC) is first employed for rapid prescreening, followed by a refinement stage utilizing two novel geometric metrics—intraclass compactness (ICC) and interclass discrimination (ICD)—to accurately quantify the separability of classes in the feature space. The main contributions of this study are summarized as follows. 1) A novel filter feature selection framework SFS-GBC is developed. This represents one of the first attempts to integrate the geometric adaptability of GBC into SFS, fun damentally shifting the evaluation paradigm from point based statistical dependency to granule-based geometric manifolds. 2) Two geometry-driven metrics, ICC and ICD, are con structed based on the distribution of granular balls. These metrics effectively capture the structural discriminability of features, offering superior robustness against boundary uncertainty compared to traditional distance-based mea sures. 3) Comprehensive experiments on 20 benchmark datasets, including high-dimensional and large-scale data, validate the effectiveness of the proposed method. The results demonstrate that SFS-GBC achieves an overall average accuracy of 85.13% across three classifiers, significantly outperforming five state-of-the-art algorithms (the runner up achieving 81.21%). The rest of this article is organized as follows. Section II reviews related work on feature selection and GrC. Section III introduces the basic concepts of GBC. Section IV details the SFS-GBC framework. Section V presents experimental results. Finally, Section VI concludes this article.

II. RELATED WORK

This section provides a comprehensive overview of existing feature selection techniques and the development of GrC, situ ating the proposed approach within the broader literature.

A. Feature Selection Algorithms

Feature selection is a crucial preprocessing technique de signed to eliminate irrelevant and redundant attributes, thereby mitigating the “curse of dimensionality” \[4\], \[5\], \[6\]. Existing methods are primarily classified into wrapper, embedded, and filter approaches \[16\]. While wrapper methods \[2\] yield high accuracy by leveraging specific learning algorithms, they suffer from prohibitive computational costs and overfitting risks. Em bedded methods \[2\] offer a compromise by integrating selection into model training, yet they remain intrinsically biased toward specific classifiers. Consequently, filter methods have gained widespread adoption in high-dimensional scenarios due to their computational efficiency and classifier independence. Traditional filter methods typically rely on point-to-point distance metrics, such as ReliefF and Fisher Score \[2\], or information-theoretic measures like MIM and mRMR \[17\], \[18\]. To better handle continuous data and structural uncer tainty, FRS theory \[19\], \[20\], \[21\] has been extensively applied, evolving from foundational fuzzy-rough reduction \[4\], \[22\] to robust, data-distribution-aware \[23\], \[24\], and multigranulation models \[25\]. Recent advancements have further expanded this paradigm to specialized domains, including semi-supervised learning \[26\], \[27\], \[28\], \[29\], unsupervised tasks \[30\], \[31\], and heterogeneous or streaming data environments\[8\], \[9\], \[11\], \[32\], \[33\], \[34\], \[35\], \[36\], \[37\], \[38\], \[39\], \[40\]. Despite this extensive progress, a critical review reveals a shared structural bottleneck: most of these traditional and ad vanced filter approaches remain anchored to a point-wise or pairwise evaluation paradigm. This fine-grained mechanism exhibits two fundamental limitations. Quantitatively, evaluating feature relevance necessitates the construction of full similarity or distance matrices, imposing an O(n2) computational com plexity that heavily restricts scalability on massive datasets\[10\]. Qualitatively, relying exclusively on pairwise distances often neglects the global geometric structure and nonconvex topo logical distribution of the data, making the subset selection highly sensitive to local boundary noise \[11\]. To overcome these deficiencies, the proposed SFS-GBC framework funda mentally shifts the evaluation from microlevel sample points to macrolevel geometric granules, effectively filtering microscopic noise while precisely capturing the topological boundaries of the classes.

B. GrC and GBC

GrC \[41\] provides a powerful information processing paradigm that simulates human cognition by abstracting data

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 3 -->

2558 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

into multiple levels of granularity. However, traditional GrC models, such as standard rough sets \[19\], often rely on rigid equivalence relations or computationally intensive fuzzy mem berships. To enhance adaptability and efficiency, GBC \[12\], \[13\] emerged as a robust alternative. By utilizing hyperspheres to adaptively cover the data space, GBC effectively bypasses com plex pairwise calculations and exhibits strong resilience to label noise. Its versatility has been validated across various domains, including classification \[13\], clustering \[12\], \[42\], knowledge transfer \[43\], and anomaly detection \[44\]. Driven by these advantages, recent studies have increasingly integrated GBC into advanced learning frameworks. Notable de velopments include unified granular-ball rough set models \[14\], multigranularity evolution \[45\], robust three-way decisions\[46\], \[47\], \[48\], and specialized feature selection models optimizing multiobjective functions \[49\] or processing multilabel data \[15\], \[50\]. However, a fundamental theoretical gap remains in the cur rent application of GBC for feature selection: the underuti lization of geometric properties during the evaluation phase. While pioneering works \[14\], \[15\], \[50\] successfully leverage granular balls to construct robust equivalence classes and ac celerate processing, their ultimate feature evaluation criteria invariably revert to granular adaptations of traditional statisti cal or information-theoretic metrics—such as rough set depen dency degrees or fuzzy mutual information. In these existing paradigms, the geometric attributes of the granules (e.g., spatial radii and centers) are exploited solely during the construction phase. Once formed, their critical spatial interactions and geo metric margins are largely discarded. Conversely, SFS-GBC rep resents a paradigm shift toward a fully geometry-driven frame work. By incorporating class-label guidance into the splitting criteria and proposing two novel metrics—ICC and ICD—our approach directly quantifies the geometric cohesion and spatial margin of the granular manifolds, bridging the persistent gap between geometric data representation and subset evaluation.

III. PRELIMINARIES

This chapter aims to establish the theoretical foundation for the proposed SFS-GBC algorithm. We will first review the core concepts from fuzzy set, which are essential for handling uncertainty in numerical data. Subsequently, we will introduce GBC, the pivotal technology that underpins our novel geometric feature evaluation framework.

A. Fuzzy Set

Real-world datasets often consist of continuous (or real valued) attributes. To handle such data without a preliminary discretization step that may cause information loss, classical rough set theory was extended by integrating it with fuzzy set theory, leading to FRS \[32\]. A core concept in FRS for handling real-valued data is the fuzzy similarity relation, which quantifies the degree of similarity between samples. Definition 1 (Fuzzy Similarity Relation): Given a universe U, a fuzzy binary relation R on U is a fuzzy similarity relation if for all x, y ∈ U it satisfies 1) Reflexivity: R(x, x)=1 2) Symmetry: R(x, y)= R(y, x) For a single feature a ∈ B, assuming the feature values are normalized to the range \[0, 1\], the similarity is typically defined as Ra(xi,xj )=1 −|xia − xja| (1)

where xia denotes the normalized value of feature a for sample xi. This metric quantifies the closeness of samples on a specific dimension. However, the classical fuzzy similarity relation Ra defined in (1) preserves all pairwise interactions, which may introduce noise and computational redundancy. To capture the local ge ometric structure at varying scales, we introduce a granularity coefficient σ to construct a truncated fuzzy similarity relation. Definition 2 (Truncated Fuzzy Similarity Relation): Given a feature a, the standard deviation of its values std(a), and a user defined granularity coefficient σ, the truncated fuzzy similarity relation Rσ a is defined as

Rσ a (xi,xj )=  Ra(xi,xj ), if |xia − xja|≤ std(a) σ 0, otherwise (2)

where Ra(xi,xj ) denotes the base fuzzy similarity defined in (1), and the term std(a) σ represents the adaptive granularity radius. Here, σ serves as a scaling factor that inversely adjusts the neighborhood size relative to the data distribution: a larger σ results in a smaller radius, retaining only strong similarity relations (fine granularity), whereas a smaller σ permits a larger radius (coarse granularity).

B. Granular-Ball Computing

GBC is an efficient and robust paradigm that represents data using multiscale hyperspheres (granular balls) instead of individual points \[12\]. Unlike traditional neighborhood models, GBC adaptively fits the data distribution through a recursive splitting process. Following the principle of justifiable granular ity in recent state-of-the-art works \[46\], \[48\], a granular ball is defined as follows: Definition 3 (Granular Ball): Given a dataset D = {x1,x2,

...,xn} in a d-dimensional space, a granular ball gb is an information granule consisting of a subset of points Xgb ⊆ D. It is formally characterized by the following attributes. 1) Geometric Center (c): Let Xgb = {x1,x2,...,xk} be the set of samples contained in the granular ball gb. The geometric center c is defined as the centroid of Xgb

c = 1 |Xgb| 

x∈Xgb x (3)

where |Xgb| denotes the number of samples in gb. 2) Radius (r): Given the center c, the radius r quantifies the average spatial spread of the granule

r = 1 |Xgb| 

x∈Xgb x − c (4)

where · denotes the Euclidean distance.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 4 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2559

3) Data Coverage (C): The data coverage of a granular ball gb is the region in the feature space that it occupies. A sample x ∈ D is considered to be covered by gb (i.e., x ∈C(gb)) if and only if its distance to the center c does not exceed the radius r

x ∈C(gb) if and only if x − c≤ r. (5)

4) Granularity Scale (s): The granularity scale is an abstract measure of the coarseness of the granule, which is intrin sically linked to its radius r. A larger r corresponds to a coarser granularity (broader data representation), while a smaller r indicates a finer granularity (more localized representation). Beyond its mathematical definition, the practical significance of the multigranularity partition lies in transforming the evalua tion paradigm from a microscopic “point space” to a macro scopic “granular-ball space” \[42\]. This transition effectively groups label-consistent samples into unified geometric entities, thereby filtering out microscopic boundary noise. Within this transformed space, the discriminative power of a feature is quan tified by the global separability of the granular manifolds \[42\]. Specifically, a discriminative feature physically optimizes this manifold by compressing the intraclass radii (enhancing ICC and maximizing the interclass spatial margins between ball centers (enhancing ICD. Thus, the multigranularity partition serves as the essential geometric foundation that enables the subsequent evaluation metrics to capture structural discriminability with both high efficiency and robustness.

C. Formal Representation of Supervised Granular-Ball Metric System

To establish a rigorous theoretical foundation for our work, we define the feature selection process within a formal information theoretic structure. Definition 4 (Supervised Granular-Ball Metric Informa tion System): Let SGB = U, A, D, R, G, E be a supervised granular-ball metric information system (SGB-MIS), where 1) U = {x1,x2,...,xn} is a nonempty finite set of samples called the universe. 2) A is the set of condition attributes (features), and D is the decision attribute set. 3) R : A × σ → Rσ A is a granulation relation mapping that generates fuzzy similarity relations under the granularity control parameter σ. 4) G : U Rσ A,D −−−→ GBS is a supervised granulation map ping that partitions U into a granular ball set GBS = {gb1, gb2,..., gbm}. 5) E : GBS → R is the geometric evaluation mechanism that quantifies the discriminative power of the granular mani fold. Definition 5 (Granular-Ball Set): Given the system SGB, the granulation mapping G generates a set GBS = {gb1, gb2,..., gbm}, where each granule gbi ∈ GBS is a tuple Xgbi ,ci,ri,Li. Here Xgbi ⊆ U is the sample subset, ci and ri

are the geometric center and radius, and Li is the purity-based decision label. The set GBS satisfies m i=1 Xgbi = U. This unified representation forms a multigranularity partition of the data space, providing a robust structural foundation for discriminative feature evaluation. Practically, this geometric ab straction shields the evaluation process from local sample noise and boundary outliers. By evaluating feature subsets based on the stability of these macroentities rather than individual samples, the ICC and ICD metrics can capture global class separability and structural margins that are often obscured in point-wise paradigms. This ensures that all subsequent feature selection operations are not merely statistical calculations, but formal, geometry-aware mappings within SGB.

IV. PROPOSED METHOD: SFS-GBC

Building upon the preliminaries, this chapter elaborates on the proposed SFS-GBC algorithm. The algorithm uniquely designs a two-stage feature evaluation process: first, it employs GC for an efficient initial feature ranking to prescreen attributes; second, it performs a fine-grained forward subset search using an adaptive granular-ball construction mechanism and a novel geometric evaluation function. The SFS-GBC framework em ploys a hierarchical evaluation logic. Here, “coarse-grained” refers to the initial global ranking for efficient prescreening, while “fine-grained” denotes the subsequent detailed geometric evaluation of candidate feature subsets. This two-stage pro cess is designed to synergistically combine the efficiency of a coarse-grained ranking with the precision of a fine-grained geometric evaluation. overall framework of the proposed method is illustrated in Fig. 1.

A. Stage I: Initial Feature Ranking Via GC

In high-dimensional spaces, an exhaustive search for the opti mal feature subset is computationally infeasible. Therefore, this first stage aims to prescreen and rank all individual features using a computationally inexpensive yet effective metric, providing a high-quality candidate list for the subsequent search. The core metric we adopt is GC. a) Designing rationale and core idea of GC: The fun damental idea is that a good feature should induce a sample relationship structure that is as consistent as possible with the ideal structure defined by the true class labels. It operates by comparing fuzzy similarity matrices, allowing it to naturally handle numerical data without a lossy discretization step. b) Defining relation matrices and inconsistency: First, we represent the relationships between samples using an N × N matrix. We establish a decision relation matrix (RD) as the ground truth and a Feature Relation Matrix (Ra) for each feature. The element-wise inconsistency between them is defined as EaΔD(i, j)= |Ra(xi,xj ) − RD(xi,xj )|. c) Computing the consistency score: Based on the incon sistency matrix, we compute the final consistency score from both global and local perspectives. Definition 6 (Global GC): Given the supervised granular-ball metric information System SGB = U, A, D, R, G, E, let EaΔD be the inconsistency matrix that captures the structural dis crepancy between a condition attribute a ∈ A and the decision attribute D over the universe U. The Global GC GCO(a, D) in

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 5 -->

2560 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

Fig. 1. Framework of the proposed SFS-GBC approach. The framework consists of four main steps. (1) Stage 1 performs an initial ranking of all features based on GC. (2) Stage 2-a initializes the feature subset with the top-ranked feature and constructs the initial representation of granular balls, calculating the initial quality score Jmax (visualized as the transformation from points to hyperspheres). (3) Stage 2-b iteratively evaluates adding subsequent ranked features, updating the selected set S if the new feature improves the geometric quality (J). (4) Stage 2-c outputs the optimal subset Sbest after the search concludes. The entire process operates within a multigranularity environment to enhance robustness.

SGB is defined as

GCO(a, D)=1 − 1 |U| 2  |U|

i=1  |U|

j=1 EaΔD(i, j) (6)

where EaΔD(i, j) denotes the degree of inconsistency between the feature relation and decision relation for the sample pair (xi,xj ) ∈ U × U. Definition 7 (Local GC): Within the systemSGB, for a specific decision equivalence class Dk ∈ U/D and the fuzzy similarity relation Ra generated by the mapping R over U, the Local GC GCL(a, Dk) is defined as:

GCL(a, Dk)= 1 |Dk| 

xi∈Dk  xj∈Dk Ra(xi,xj )  xl∈U Ra(xi,xl) (7)

where Ra(xi,xj ) represents the microgranule membership be tween samples within the same decision class relative to the entire universe U. To establish the pre-screening mechanism Epre of our formal system SGB, the final evaluation score for a single feature a ∈ A is formulated by integrating its global and local structural consistencies

GC(a, D)= GCO(a, D)+ 1 |U/D| 

Dk∈U/D GCL(a, Dk) (8) where |U/D| is the total number of decision classes. The system computes the GC(a, D) score for each candidate attribute in A and generates a descending ranking. This ranking acts as a structural filter, ensuring that the subsequent supervised granu lation mapping G only operates on highly discriminative feature subsets. GC in Stage I quantifies the global capability of a feature to preserve the intrinsic neighborhood structure consistent with decision classes. By ranking features based on GC, we focus on a “structure-first” search trajectory. Ensuring that the forward search is initialized and guided by top-GC features guarantees that the granular balls are constructed within a high-quality geometric subspace from the outset. d) Theoretical justification of the hierarchical architec ture: The SFS-GBC framework is structurally designed as a hierarchical “ coarse-to-fine” evaluation system. The first stage serves as a computationally efficient statistical filter. Mathemat ically, the overall GC GCO(a, D) relies on the inconsistency matrix EaΔD(i, j)= |Ra(xi,xj ) − RD(xi,xj )|. As evidenced by our implementation, this element-wise matrix arithmetic operates with a time complexity of O(|U| 2) per attribute. While this matches the complexity order of traditional neighborhood relations, its role in SFS-GBC is fundamentally different: it acts as a one-time prescreening operator to identify structurally viable attributes. By utilizing this mathematically straightforward matrix op eration for initial coarse ranking, the system rapidly prunes

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 6 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2561

the high-dimensional search space. This ensures that the subsequent fine-grained geometric evaluation—which requires iterative manifold construction—is executed exclusively on a limited subset of elite candidates. This hierarchical design avoids the prohibitive cost of performing expensive spatial partitioning on redundant features, thereby establishing a strategic balance between statistical screening and geometric precision.

B. Stage II: Adaptive Feature Selection Based on Granular-Ball Geometry

After the initial ranking, this stage performs a refined subset search. The core innovation is a novel evaluation system based on the geometric properties of an adaptively constructed granular ball representation. 1) Construction of the Granular-Ball Representation: a) Adaptive granular-ball construction and splitting: Our process is inspired by the adaptive clustering framework of GBC \[12\]. For each class, its samples form an initial “super granular-ball,” which is then recursively split using k-means (k =2) until the granular ball is refined based on explicit geo metric constraints. Splitting is governed by explicit geometric constraints: a granular ball is eligible for partition only if  |Xgb| > |U|. Adhering to the principle of justifiable granularity \[46\], \[48\], we balance coverage and homogeneity to establish a robust geometric basis. The granulation process terminates when local compactness no longer improves \[i.e., mparent ≤ min(m1,m2)\], thereby preventing overfitting and ensuring structural stability. b) Foundational metrics of the granular-ball represen tation: To evaluate feature discriminability, we first establish a multilevel quantification of the granular-ball structure. The following definitions formulate the intrinsic quality of granules (purity and weighted purity), the spatial importance of samples (sample relative centrality), and the structural density (granule compactness). These metrics serve as the essential building blocks for our core ICC and ICD criteria, ensuring the evaluation captures both local cluster purity and global class separability. Definition 8 (Granular Ball Purity): Within the system SGB, for any granular ball gb ∈ GBS generated by the supervised mapping G, let Xgb ⊆ U be its covered sample set and D = {L1,L2,...,LNc } be the decision attribute classes. The granu lar ball purity pgb is defined as

pgb = max1≤i≤Nc |{x ∈ Xgb | label(x)= Li}| |Xgb| (9)

where |Xgb| is the number of samples in gb, and the numer ator represents the count of the majority class. This measure characterizes the label homogeneity of the granule under the supervision of D. Definition 9 (Weighted Purity of Granular Ball): Given the granular ball set GBS generated within SGB, for a specific ball gb ∈ GBS with purity pgb and cardinality |gb|, the weighted purity wgb is defined to evaluate its structural significance in the universe

wgb = |gb|· pgb

maxgb ∈GBS(|gb |· pgb	) (10) where GBS is the global set of all granular balls partitioned by G, and wgb ∈ \[0, 1\] represents the integrated quality and scale of the granule within the formal system. Definition 10 (Sample Relative Centrality): Given a sample x ∈ Xgb enclosed within a granular ball gb ∈ GBS with geo metric center cgb and radius rgb in a feature subspace B ⊆ A, the sample relative centrality φB(x, gb) is defined as

φB(x, gb) = max  0, 1 − dB(x, cgb)

rgb +   (11)

where dB(·) denotes the Euclidean distance in the subspace B, and  is a small constant to ensure numerical stability. This metric quantifies the geometric contribution of an individual sample x to the internal cohesion of its parent granule. Definition 11 (Granule Compactness): For a granular ball gb ∈ GBS containing the sample subset Xgb ⊆ U, the granule compactness CB(gb) over the feature subspace B ⊆ A is de fined as the mathematical expectation of the centrality of its constituent samples

CB(gb)= 1 |Xgb| 

x∈Xgb φB(x, gb) (12)

where |Xgb| represents the number of samples in the ball. In the context of the evaluation mechanism E, a higher CB(gb) indicates that the geometric manifold of the granule is densely concentrated around its center in the specified subspace B. 2) Feature Subset Evaluation Based on Geometric Distribu tion: Building upon the foundational granular metrics, we derive two comprehensive geometric indicators—ICC and ICD—to evaluate the discriminative power of a feature subset. a) Derivation of ICC: The ICC metric quantifies the global internal cohesion of a class distribution by aggregating the structural compactness of its constituent local granules. Beyond its formal measurement, ICC serves as a critical indicator of the manifold’s structural stability. A high ICC value implies that the selected features effectively concentrate the data within tight geometric boundaries, thereby enhancing the classifier’s robustness against internal data dispersion and local noise. Definition 12 (ICC): Consider a decision class Dk ∈ U/D in SGB. Let GBSk = {gb1, gb2,..., gbm} be the subset of granular balls generated by the supervised mapping G for this class. The ICCB(Dk) over a feature subspace B ⊆ A is defined as the average compactness of all granules in that class

ICCB(Dk)= 1 |GBSk| 

gb∈GBSk CB(gb). (13)

By substituting the definitions of microscopic centrality and compactness into (13), we obtain the integrated form used for the system’s actual computation

ICCB(Dk)= 1 |GBSk| 

gb∈GBSk  1 |gb|

- 

x∈gb max  0, 1 − dB(x, cgb)

rgb +   (14)

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 7 -->

2562 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

where a value closer to 1 indicates a tighter, more cohesive geometric data distribution for class Dk within the granular manifold. b) Derivation of ICD in SGB: To complete the evaluation mechanism E, the ICD metric is introduced to quantify the geometric separability between different decision classes. We first define the separation at the microgranule level and then aggregate it to the macroclass level. Definition 13 (Intergranular Separation): Within the geo metric space generated by G, given two granular balls gbi and gbj belonging to different decision classes, their spatial separation over the feature subspace B (where |B| denotes the number of currently selected features) is quantified using a dimension normalized linear margin function

Sep(gbi, gbj )=1 − max 0, dB(ci,cj ) − max(ri,rj )  |B| (15) where c, r, and dB(ci,cj ) denote the geometric center, radius, and Euclidean distance in subspace B, respectively.  |B| nor malizes dimensions against distance inflation, while separation is penalized only if the distance between centers exceeds the balls’ maximum radius. Definition 14 (ICD): Given two distinct decision classes Dξ,Dζ ∈ U/D in the system SGB, with their corresponding granular ball subsets GBSξ and GBSζ partitioned by G, the ICD is defined as the average spatial separation between all pairs of cross-class granules

ICDB(Dξ,Dζ )= 1 |GBSξ|·|GBSζ |

- 

gbi∈GBSξ 

gbj∈GBSζ Sep(gbi, gbj ). (16)

This metric effectively captures the geometric boundary margin between classes within the formal system, where a higher value implies superior discriminative separability for the evaluation operator E. This hierarchical derivation demonstrates that our metrics provide a robust statistical estimation of the global geometric structure, constructed from local granular properties. c) Illustrative example: To provide a concrete geometric illustration, a toy dataset and its corresponding step-by-step calculations for ICC and ICD are provided in Table S-I and Table S-II of the Supplementary Material, respectively. This example demonstrates how the granular ball representation effectively captures the internal cohesion and spatial separation of data granules. 3) Property Analysis: To formally establish the mathemat ical soundness of our proposed framework, this subsection presents several key theoretical properties. We demonstrate the boundedness of the evaluation metrics, the theoretical consis tency through granular degeneracy, and the guaranteed conver gence of the forward search algorithm. Proofs for these proper ties are provided in the Supplementary Material, Section IV. Property 1 (Boundedness of the Evaluation Measures): Given a feature subset B and decision classes Dk,Dξ,Dζ , the proposed metrics satisfy 0 ≤ ICCB(Dk) ≤ 1 and 0 ≤ ICDB(Dξ,Dζ ) < 1. Proof: See Supplementary Material, Section IV. Property 2 (Granular Degeneracy): Let Dpoint be the tra ditional point-based metric space. As the granular radius ap proaches zero (rgb → 0), the granular evaluation metrics degen erate consistent with point-based metrics: 1) ICCB(Dk) → 1, indicating a lossless representation; 2) ICDB(Dξ,Dζ ) struc turally degenerates to a point-wise Gaussian kernel distance; and 3) the computational complexity degenerates to O(N2), confirming that SFS-GBC generalizes traditional distance-based methods. Proof: See Supplementary Material, Section IV. Theorem 1 (Convergence of SFS-GBC): The proposed SFS GBC algorithm is guaranteed to converge to a final feature subset Sbest within a finite number of iterations. Proof: See Supplementary Material, Section IV. 4) Overall Evaluation and Feature Selection Criterion: Hav ing defined the foundational geometric indicators, this section details their integration into a unified evaluation function. We then formulate the overall feature selection criterion that guides the forward search process. Furthermore, we establish a theo retical connection between our proposed geometric metrics and classical statistical measures of class separability, grounding our method in established theory. Definition 15 (Overall Feature Subset Evaluation Function): Given a feature subset B, the average ICC across all classes, the average ICD across all pairs of classes, and a balancing pa rameter α ∈ \[0, 1\], the overall feature subset evaluation function JB(D) is defined as

JB(D)= α · 1 |U/D| |U/D  |

k=1 ICCB(Dk)

+ (1 − α) · 2 |U/D|(|U/D|− 1)

× 

ξ<ζ ICDB(Dξ,Dζ ) (17)

where the balancing parameterαis fixed at 0.5 to reflect the equal importance of ICC and ICD, thereby maintaining an objective equilibrium between internal cohesion and spatial separation for evaluating feature discriminative power. Definition 16 (Feature Importance): Given a selected feature set S, a candidate feature a/∈ S, and a selection threshold λ, the feature importance Imp(a, S; D) is defined as

Imp(a, S; D)= JS∪{a}(D) − λ · JS(D). (18)

C. Algorithm Summary and Complexity Analysis

To enhance robustness against the choice of granularity pa rameter σ, we introduce a multigranularity analysis mecha nism by iterating through a discrete spectrum of scales Σ= {σ1,σ2,...,σT }, as detailed in Algorithm1. From a topological

perspective, this iteration is not merely a naive hyperparameter search, but rather a physical multiscale topological scanning process. Real-world high-dimensional data typically exhibit

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 8 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2563

heterogeneous geometric structures. Relying on a single fixed scale σ inevitably introduces an evaluation bias: an overly coarse granularity over-smooths local boundaries, while an overly fine granularity over-fits microscopic noise. As recently corrobo rated by Zhou et al. \[51\], evaluating complex data strictly at a single “optimal” scale results in the irreversible loss of multiscale semantic information. To strictly quantify the scale invariant discriminative power of a feature subset S, let GBS(σ) denote the geometric granular manifold generated at scale σ. The evaluation mechanism extracts the maximum structural margin response across the entire scale-space spectrum

∂S = max σ∈Σ E(S, GBS(σ)). (19)

This formalization mathematically guarantees that the feature discriminability is derived from genuine geometric separabil ity across continuous spatial resolutions, rather than being an accidental artifact of a specific boundary threshold. The final selected subset Sbest is the one yielding the highest evaluation score ∂best across all tested granularities. Regarding computational efficiency, the complexity primar ily consists of the prescreening stage (O(d ·|U| 2)) and the

geometric search stage (O(m · dsub ·|GBS| 2)), where dsub is the size of the prescreened subset. Notably, while the initial screening involves an O(|U| 2) matrix operation, the subsequent iterative search phase—which is the main bottleneck in tradi tional models—is reduced to O(|GBS| 2). Since |GBS||U|, SFS-GBC significantly mitigates the total computational burden compared to traditional neighborhood-based models that man date repeated O(|U| 2) dependency calculations throughout the

search process.

V. EXPERIMENTS AND ANALYSIS

This section details the comprehensive experimental evalu ation conducted to validate the performance of the proposed SFS-GBC algorithm. We first describe the experimental setup, including datasets, comparison algorithms, evaluation metrics, and parameter settings. Subsequently, we present and analyze the comparative results against state-of-the-art methods, fol lowed by an ablation study to assess the contribution of key components, a parameter sensitivity analysis, and finally, a sta tistical significance analysis to rigorously confirm our findings.

A. Experimental Setup

1) Datasets: To comprehensively validate the performance of the proposed algorithm, this study utilizes 20 benchmark datasets sourced from public repositories, specifically the UCI machine learning repository1 and the Arizona State University (ASU) datasets.2 These datasets, selected to represent a broad spectrum of real-world scenarios, exhibit significant diversity in sample size, feature dimensionality, and class distribution. Detailed characteristics of each dataset are presented in Table I. During the data preprocessing stage, missing values were im puted using the maximum probability value approach, and all

1https://archive.ics.uci.edu/ 2https://lib.asu.edu/data/datasets Algorithm 1: The SFS-GBC Algorithm : Supervised Fea ture Selection Guided by Granular-Ball Computing.

numerical features were scaled to the range \[0, 1\] via min–max normalization to mitigate the influence of differing feature mag nitudes and ensure fair distance calculations. 2) Compared Algorithms: To objectively evaluate the ef ficacy of SFS-GBC, we selected five representative state of-the-art feature selection algorithms for comparison. These algorithms represent a range of recent state-of-the-art tech niques, providing a robust baseline for performance assessment: DRFFS \[9\], FSFrMI \[17\], IFSNR \[35\], KND-UFS \[31\], and MRNG \[34\]. Key parameters for these comparison algorithms were carefully set according to the recommendations provided in their respective original publications or using widely accepted default values where applicable, ensuring a fair and rigorous comparative evaluation. For reproducibility, the detailed param eter configurations are provided in Table S-VI of the Supple mentary Material. To provide a theoretical baseline for efficiency comparison, Table II contrasts the computational complexity of SFS-GBC with these competitors. Traditional neighborhood-based meth ods (e.g., DRFFS, FSFrMI) inherently suffer from an O(m · d · n2) complexity because they mandate repeated point-wise dis tance computations within the recursive search loop. In contrast, SFS-GBC restricts the O(n2) operation to a one-time statistical

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 9 -->

2564 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

TABLE I DATASET CHARACTERISTICS

TABLE II COMPUTATIONAL COMPLEXITY COMPARISON

prescreening phase. By shifting the intensive iterative search exclusively to the granular-ball manifold (O(|GBS| 2)), and

given that |GBS| n, the proposed hierarchical architecture fundamentally bypasses the repetitive computational bottleneck, ensuring superior scalability on large-scale datasets. 3) Evaluation Metrics and Parameter Settings: Three key metrics are used to comprehensively evaluate algorithm perfor mance from different perspectives. 1) Classification Accuracy (ACC): Measures the discrimina tive power of the selected feature subset by calculating the proportion of correctly classified samples. This is the primary indicator of effectiveness. 2) Standard Deviation (SD): Accompanies ACC results to reflect the stability and consistency of the algorithm across multiple cross-validation folds and repetitions. Smaller SD indicates higher stability. Classifier configurations and experimental setup details are standardized for all algorithms as follows: 1) Classifiers: Three diverse classifiers are used to assess the generalization ability of the selected feature subsets: K Nearest Neighbors (KNN) with k =5, Classification and Regression Trees (CART) with a maximum depth of 10 to prevent overfitting, and Gaussian Naive Bayes (GNB) known for its efficiency. 2) Validation: A validation strategy is employed: 10-fold cross-validation is repeated 3 times. The final performance TABLE III KNN CLASSIFIER PERFORMANCE COMPARISON (ACC % ± SD)

TABLE IV CART CLASSIFIER PERFORMANCE COMPARISON (ACC % ± SD)

is reported as the mean ± standard deviation across these 30 runs, providing reliable estimates. 3) Platform: All experiments were conducted on a consistent platform: Intel Core i9-12900 K CPU, 32 GB RAM, NVIDIA RTX 3090 GPU; using Python 3.9 and the scikit learn library (version 1.2.2) for algorithms and evaluation. For our proposed SFS-GBC algorithm, the multigranularity analysis parameter σ was varied within the range \[0.1, 1.5\] with a step of 0.1 during the experiments presented in Section V-D. The feature importance threshold λ was set to 0.96. The final reported performance in Section V-B reflects the best accuracy achieved across this multigranularity range. Specific parame ters and methodology for the ablation study are detailed in Section V-C.

B. Performance Comparison With State-of-the-Art Algorithms

This section presents the comparative performance analysis of the proposed SFS-GBC algorithm against the selected competi tors. Detailed classification accuracy results for KNN, CART, and GNB classifiers are presented in Tables III, IV, and V, respectively. The highest accuracy for each dataset and classifier is highlighted in bold. A detailed dataset-by-dataset analysis comparing SFS-GBC with baseline methods can be found in the Supplementary Material, Fig. S-2 and S-3. Key conclusions drawn from these results are as follows. 1) Consistent superiority across diverse classifiers: SFS-GBC consistently achieves the highest average

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 10 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2565

TABLE V GNB CLASSIFIER PERFORMANCE COMPARISON (ACC % ± SD)

classification accuracy across KNN (89.59%), CART (81.99%), and GNB (83.80%) classifiers, demonstrating its versatility and effectiveness. 2) Strong performance on individual datasets: SFS-GBC secures the top accuracy on the majority of datasets for each classifier (13 for KNN, 9 for CART, 8 for GNB), indicating its ability to adapt to diverse data structures. 3) Significant overall advantage: The overall average accu racy of SFS-GBC across all classifiers (85.13%) is notably superior to the runner-up DRFFS (81.21%), highlighting the practical value of the proposed geometry-guided ap proach. 4) Compactness and efficiency: SFS-GBC excels in elimi nating redundancy, achieving the lowest average feature count (6.47) among all competitors (see Table S-V in the Supplementary Material). This confirms its ability to identify a “concise and precise” subset, significantly reducing dimensionality without compromising classifi cation accuracy. To visually analyze the selection process, Fig. 2 presents the performance curves using the KNN classifier as a representative example. Corresponding curves for CART and GNB classifiers are available in the Supplementary Material, Fig. S-2 and S-3. For visualization clarity, the x-axis range is adapted (2–20 fea tures for low-dim, 5–50 for high-dim) \[42\]. Two key patterns emerge: Firstly, SFS-GBC (red line) often exhibits a steeper initial ascent, especially on high-dimensional datasets (e.g., AL LAML, GLIOMA, ORL, and Yale), indicating effective priori tization of discriminative features. Second, SFS-GBC typically reaches a high-performance plateau earlier than competitors like FSFrMI (which often plateaus at lower levels on datasets such as ALLAML, GLIOMA, and ORL), demonstrating its ability to find parsimonious yet effective subsets. Furthermore, the 3-D bar chart in Fig. 3 provides a global overview, visually confirming SFS-GBC’s leadership based on average accuracy across classifiers. The superior performance, particularly on datasets with potential geometric separability (e.g., ORL, Wine, Prostate), can be attributed to the ICC and ICD metrics. Unlike methods relying solely on statistical criteria, SFS-GBC directly evaluates the geometric quality (compactness and separation) of the data representation induced by feature subsets, leading to selections conducive to simpler and more robust classification boundaries. C. Ablation Study

To rigorously investigate the individual contributions of the GC ranking and ICC/ICD evaluation stages, we conducted an ablation study comparing the full SFS-GBC algorithm against two variants. 1) Experimental Design: The study used five representative datasets (Connectionist, Wine, Musk, Cancer, and Cervical). Performance was assessed using KNN, CART, and GNB clas sifiers via 10 repetitions of 10-fold cross-validation, consistent with the main experiments. The algorithm variants compared were defined as follows.  SFS-GBC (Full): The complete two-stage algorithm, op erating across σ ∈ \[0.1, 1.5\] to find its best performing subset, using λ =0.96.  SFS-GBC-NoGC: Omits the GC stage, performing for ward search directly using ICC/ICD evaluation (λ =0.96) across the same σ range.  SFS-GBC-GCOnly (k = kfull): Selects the top-k features based solely on the GC ranking from its best σ, where k matches the feature count selected by the “Full” variant under its best σ for that dataset, ensuring a fair comparison at the same feature subset size.

2) Results and Analysis: Table VI summarizes the overall average performance, reflecting the best result found for each variant across the multigranularity analysis on the five selected datasets. Fig. 4 provides a visual comparison. The analysis confirms the value of each stage as follows. 1) Superiority of the complete framework: SFS-GBC (Full) achieved the best overall performance, leading in average accuracy (0.8795) with an average of 9.80 features (see Table VI). 2) Necessity of GC ranking: The NoGC variant performed poorly, selecting very few features (average 1.20) and yielding significantly lower accuracy (0.6817). Discus sion: The fundamental reason for this failure is that di rectly applying geometric evaluation (ICC/ICD) in a mas sive, unpruned high-dimensional space causes the forward search to easily get trapped in local optima. Without the GC stage acting as a global heuristic sieve, the algorithm encounters severe boundary ambiguity and stops prema turely. This proves that GC is essential for guaranteeing computational direction and structural stability. 3) Value of ICC/ICD refinement: Comparing Full and GCOnly at the same average feature count (9.80), the Full variant achieved higher average accuracy (0.8795 vs. 0.8560). Discussion: The performance gap (approx. 2.35 percentage points) demonstrates the inherent limitation of purely statistical rankings. While GC effectively filters irrelevant features, it ignores the physical spatial distribu tion of classes. ICC/ICD compensates for this by explicitly optimizing the geometric margin and spatial cohesion, proving that fine-grained geometric refinement is indis pensable for discovering the most discriminative feature combination. Fig. 4 visually confirms the superior accuracy-feature count trade-off of the complete SFS-GBC framework. In summary, these ablation results provide solid empirical evidence for our

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.


<!-- Page 11 -->

2566 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

Fig. 2. Algorithm performance comparison across all 20 datasets using the KNN classifier (representative example). Note the dynamic x-axis for low-dimensional (2-20 features) and high-dimensional (5-50 features) datasets. Corresponding curves for CART and GNB classifiers are available in the Supplementary Material, Fig. S-1 and S-2.

TABLE VI ABLATION STUDY:OVERALL AVERAGE PERFORMANCE COMPARISON (BEST ACROSS σ ∈ \[0.1, 1.5\] ON FIVE DATASETS)

hierarchical “coarse-to-fine” architecture. The limitation here, however, is that maintaining two stages inherently increases the algorithmic design complexity. Future optimization could focus on fusing these two stages into a single, mathematically unified objective function to further streamline the process. Crucially, these ablation results provide solid empirical evi dence for the hierarchical “coarse-to-fine” architecture proposed in Section IV. The significant increase in computational time upon removing Stage I (GC) confirms its critical role as an efficient O(|U| 2) heuristic sieve that prunes the search space. Conversely, the drastic decline in classification accuracy when bypassing Stage II (ICC/ICD) validates that geometric man ifold evaluation is mathematically essential for capturing the fine-grained discriminability that statistical metrics lack. Thus, the two stages synergistically balance computational scalability with spatial precision.

D. Parameter Sensitivity Analysis

The SFS-GBC algorithm incorporates two key parameters: the feature selection threshold λ and the multigranularity analy sis parameter σ. This section analyzes the algorithm’s sensitivity to these parameters to provide practical guidance. Discussion and limitations: The observed inverted U shape behavior mathematically reflects the classic redundancy relevance tradeoff. An overly small λ (e.g., < 0.92) acts too leniently, allowing redundant features with marginal geometric contributions to enter the subset, leading to model overfitting.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 12 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2567

Fig. 3. Comparison of average classification accuracy across all datasets for each algorithm and classifier. SFS-GBC (highlighted) consistently achieves the highest average performance.

Fig. 4. Ablation study performance comparison based on average results over 5 datasets (connectionist, wine, musk, cancer, and cervical). The chart visualizes the tradeoff between overall average accuracy (red bars, left axis) and the average number of selected features (blue bars, right axis) for the three algorithmic variants, reflecting their best performance found across the tested multigranularity range (σ ∈ \[0.1, 1.5\]).

Conversely, a λ approaching 1.0 becomes excessively stringent, prematurely rejecting features that carry crucial complementary spatial information. While the range \[0.95, 0.96\] shows robust superiority, a current limitation is that λ acts as a rigid, dataset agnostic threshold. In highly unbalanced data spaces, a static λ might fail to adapt to varying local densities, suggesting a need for dynamic, adaptive thresholds in future iterations. 1) Analysis of Parameter σ (Multigranularity Analysis Pa rameter): Parameter σ defines the granularity scale for fuzzy similarity. We tested σ within \[0.5, 2.0\]. Insights: 1) Accuracy is sensitive to σ; too small σ leads to coarse granularity, too large Fig. 5. Parameter sensitivity analysis on the Cancer dataset.

Fig. 6. Parameter sensitivity analysis on the SPECTF Heart dataset.

may increase noise sensitivity. 2) Peak performance was stably achieved across datasets when σ ∈ \[1.2, 1.3\]. The relationship between λ, σ, and accuracy is visualized in 3-D surface plots for representative datasets (Cancer, SPECTF Heart, Wine) in Fig. 5–7. Discussion and limitations: The design of the scanning range \[0.5, 2.0\] aims to cover the entire topological transition of the

granular balls. As σ decreases, the granular balls become overly coarse, blurring the distinct geometric boundaries between different classes (underfitting the manifold). As σ increases excessively, the balls shatter into fragmented microstructures, severely amplifying local noise (overfitting). The superiority of our multigranularity approach lies in its ability to scan this range to align the granular balls perfectly with the intrinsic topolog ical scale of the data. However, the primary limitation here is

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 13 -->

2568 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

Fig. 7. Parameter sensitivity analysis on the Wine dataset.

computational. Exhaustively scanning σ introduces significant overhead. Furthermore, establishing the optimal range \[1.2, 1.3\] remains an empirical observation rather than a theoretically bounded derivation. Developing a self-adaptive σ optimiza tion mechanism without heuristic scanning is a critical next step. 2) Analysis of Parameter α (Balance Coefficient): The pa rameter α serves as a crucial balance coefficient between the ICC and ICD in our proposed evaluation metric. To evaluate its impact on the feature selection performance, we conducted sensitivity analysis by varying α from 0.1 to 0.9 across multiple datasets. The experimental results indicate that the algorithm achieves optimal and stable classification accuracy when α is in the range of \[0.3, 0.6\]. Conversely, extreme values (e.g., α< 0.2 or α> 0.8) lead to a noticeable decline in performance, con firming that both local geometric compactness and global class separability are indispensable. Consequently, we set α =0.5 for all experiments to assign equal importance to both properties. Due to space limitations, the detailed 3-D visualization Fig. S-1 and a comprehensive analysis of α are provided in Section II of the Supplementary Material. Discussion and Limitations: This performance stability within the middle range fundamentally validates our core geometric hypothesis: a high-quality feature space must simultaneously possess tight internal cohesion (governed by ICC) and clear external boundaries (governed by ICD). Leaning too heavily on α> 0.8 prioritizes separation but neglects internal scattering, while α< 0.2 forces data together but risks class overlapping. Setting α =0.5 successfully guarantees this physical synergy. However, a limitation of this fixed assignment is that it assumes ICC and ICD are always equally important. In certain specific scenarios—such as severely imbalanced datasets or overlapping boundary anomaly detection—the model might theoretically benefit from an asymmetric, dynamically learned α to prioritize either recall or precision. TABLE VII FRIEDMAN STATISTICS AND CRITICAL VALUE

E. Statistical Significance Analysis

While experiments numerically demonstrate SFS-GBC’s ad vantages, statistical validation confirms the significance of these differences. We employed the Friedman test\[5\], a recommended nonparametric method for comparing multiple algorithms (k = 6) across multiple datasets (N = 20). Let r j i be the rank of algorithm j on dataset i. The average rank for algorithm j is Rj = 1 N N i=1 r j i . The null hypothesis (H0) assumes all algo rithms perform equally. The Friedman statistic, χ2 F , follows a chi-squared distribution with k − 1 degrees of freedom

χ2 F = 12N k(k + 1) (  k

j=1 R2 j − k(k + 1)2 4 )

. (20)

For better accuracy with our sample size, we use the Iman and Davenport correction, yielding the FF statistic, which follows an F-distribution with (k − 1) and (k − 1)(N − 1) degrees of freedom

FF = (N − 1)χ2 F N(k − 1) − χ2 F . (21)

We conducted the Friedman test on results from KNN, CART, and GNB classifiers (see Table VII). Since all calculated FF val ues (KNN: 7.910, CART: 7.476, GNB: 5.541) are significantly greater than the critical value F(5, 95) = 2.31 at a significance level of α =0.05, we reject the null hypothesis. This confirms that statistically significant differences exist among the perfor mances of the compared algorithms. Having confirmed significant differences, the Nemenyi post hoc test was employed for pairwise comparisons. It determines a Critical Difference (CD) value; if the difference between the average ranks of two algorithms exceeds CD, their performance is significantly different. CD is calculated as follows:

CD = qα  k(k + 1) 6N (22)

where qα is the critical value from the Studentized range statistic distribution. With N = 20, k =6, and α =0.05, q0.05 is 2.850, yielding CD ≈ 1.686. Pairwise comparisons are visualized in CD diagrams (Figs. 8–10), where algorithms are plotted by average rank, and lines connect those not significantly different. The CD diagrams reveal: 1) SFS-GBC consistently achieves the best (lowest) average rank across all three classifiers. 2) Specif ically, SFS-GBC’s performance is statistically significantly su perior to FSFrMI and IFSNR across all tested classifiers (their average rank differences consistently exceed the CD of 1.686). 3) SFS-GBC maintains statistically comparable performance (rank difference within CD) to the strongest baseline, DRFFS,

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->


<!-- Page 14 -->

XU et al.: SUPERVISED FEATURE SELECTION GUIDED BY GRANULAR-BALL COMPUTING 2569

Fig. 8. Nemenyi post-hoc test results (CD diagram) for the KNN classifier.

Fig. 9. Nemenyi post-hoc test results (CD diagram) for the CART classifier.

Fig. 10. Nemenyi post-hoc test results (CD diagram) for the GNB classifier.

firmly confirming its robust position among the state-of-the-art methods. In summary, statistical tests robustly corroborate SFS GBC’s superior performance observed numerically, establishing its statistical significance and reliability.

VI. CONCLUSION

In this article, we have proposed a novel two-stage framework, named SFS-GBC, to address the challenges of feature selection in high-dimensional, numerical data. The core of our algorithm lies in its unique architecture: it first employs GC to perform an efficient, coarse-grained ranking of all features. Subsequently, in the second stage, we introduce a novel geometric evaluation system based on GBC, which utilizes ICC and ICD metrics to conduct a fine-grained forward search for optimizing the feature subset. To comprehensively validate the efficacy of SFS-GBC, we designed and executed four exhaustive sets of experiments. The results provide compelling evidence of the superiority of our proposed method. 1) In the performance comparison against several state-of the-art feature selection algorithms, SFS-GBC consis tently achieved the highest average classification accu racy across multiple classifiers (KNN, CART, and GNB) and numerous benchmark datasets, attaining an overall average accuracy of 85.13%, superior to the next-best algorithm. 2) The ablation study confirmed the synergistic effect of our two-stage framework design. Both the GC coarse ranking stage and the ICC/ICD fine-grained selection stage proved to be indispensable, and their combina tion was critical to achieving the algorithm’s exceptional performance. 3) The parameter sensitivity analysis demonstrated that SFS GBC exhibits good stability within the recommended parameter intervals, providing scientific guidance for pa rameter tuning in practical applications. 4) Finally, the statistical analysis, including the Friedman test and the Nemenyi post-hoc test, provided irrefutable evidence that the performance advantage of SFS-GBC is statistically significant. In this article, we proposed a two-stage geometry-driven feature selection framework based on GBC. Rather than relying on traditional statistical metrics or point-wise distances, our method fundamentally geometricizes the evaluation process. By introducing ICC and ICD, the framework explicitly quantifies the structural margins and spatial cohesion of data classes. This hierarchical approach successfully bridges the gap between the efficiency of coarse-grained global ranking and the precision of fine-grained manifold evaluation, ensuring robust subset selec tion in complex, high-dimensional spaces. Future research will focus on three promising directions to further enhance the framework. First, we will explore linearized consistency mappings and distributed matrix computation to resolve the computational bottleneck of the Stage I prescreening, ensuring the entire pipeline scales linearly to massive datasets. Second, we aim to develop self-adaptive granularity control mechanisms that can dynamically identify the optimal resolution without heuristic parameter tuning. Finally, we plan to extend these geometric evaluation principles to semi-supervised envi ronments and integrate adaptive granular resampling to address severe class imbalance problems.

REFERENCES

\[1\] W. Ding, C.-T. Lin, and W. Pedrycz, “Multiple relevant feature ensemble selection based on multilayer co-evolutionary consensus mapreduce,” IEEE Trans. Cybern., vol. 50, no. 2, pp. 425–439, Feb. 2020. \[2\] R. O. Duda, P. E. Hart, and D. G. Stork, Pattern Classification. Hoboken, NJ, USA: Wiley, 2012. \[3\] Y. Chen, W. Ding, J. Huang, W. Zhang, and T. Zhou, “Multigranu larity fuzzy autoencoder for discriminative feature selection in high dimensional data,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 9, pp. 17433–17447, Sep. 2025. \[4\] R. Jensen and Q. Shen, “Fuzzy–rough attribute reduction with application to web categorization,” Fuzzy Sets Syst., vol. 141, no. 3, pp. 469–485, 2004. \[5\] J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” J. Mach. Learn. Res., vol. 7, no. Jan., pp. 1–30, 2006. \[6\] C. Wang, Y. Zhang, S. An, and T. Deng, “Adaptive feature selection based on fuzzy rough set fusion model with class variance,” Pattern Recognit., vol. 170, 2026, Art. no. 112014. \[7\] S. Yan, J. Qian, Y. Yu, and Y. Ni, “A feature selection method driven by fuzzy implication granularity,” Eng. Appl. Artif. Intell., vol. 158, 2025, Art. no. 111298. \[8\] N. Wang and E. Zhao, “A new method for feature selection based on weighted k-nearest neighborhood rough set,” Expert Syst. With Appl., vol. 238, 2024, Art. no. 122324.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

<!-- Image omitted -->

<!-- Image omitted -->

<!-- Image omitted -->


<!-- Page 15 -->

2570 IEEE TRANSACTIONS ON FUZZY SYSTEMS, VOL. 34, NO. 8, AUGUST 2026

\[9\] C. Wang, C. Wang, Y. Qian, and Q. Leng, “Feature selection based on weighted fuzzy rough sets,” IEEE Trans. Fuzzy Syst., vol. 32, no. 7, pp. 4027–4037, Jul. 2024. \[10\] Q. Hu, D. Yu, J. Liu, and C. Wu, “Neighborhood rough set based heteroge neous feature subset selection,” Inf. Sci., vol. 178, no. 18, pp. 3577–3594, 2008. \[11\] X. Yang et al., “Feature selection with local density-based fuzzy rough set model for noisy data,” IEEE Trans. Fuzzy Syst., vol. 31, no. 5, pp. 1614–1627, May 2023. \[12\] S. Xia, J. Xie, and G. Wang, “GBC: An efficient and adaptive clustering algorithm based on granular-ball,” 2022, arXiv:2205.14592. \[13\] S. Xia, H. Zhang,W. Li, G.Wang, E. Giem, and Z. Chen, “GBNRS: A novel rough set algorithm for fast adaptive attribute reduction in classification,” IEEE Trans. Knowl. Data Eng., vol. 34, no. 3, pp. 1231–1242, Mar. 2022. \[14\] S. Xia et al., “GBRS: A unified granular-ball learning model of pawlak rough set and neighborhood rough set,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 1, pp. 1719–1733, Jan. 2025. \[15\] L. Sun, Q. Zhang, W. Ding, T. Wang, and J. Xu, “FCPFS: Fuzzy granular ball clustering-based partial multilabel feature selection with fuzzy mutual information,” IEEE Trans. Emerg. Topics Comput. Intell., vol. 9, no. 1, pp. 590–606, Feb. 2025. \[16\] R. Jensen and Q. Shen, “New approaches to fuzzy-rough feature selection,” IEEE Trans. Fuzzy Syst., vol. 17, no. 4, pp. 824–838, Aug. 2009. \[17\] Z. Wang, H. Chen, Z. Yuan, X. Yang, P. Zhang, and T. Li, “Exploiting fuzzy rough mutual information for feature selection,” Appl. Soft Comput., vol. 131, 2022, Art. no. 109769. \[18\] J. Jiang, X. Zhang, and Z. Yuan, “Feature selection for classification with spearman’s rank correlation coefficient-based self-information in divergence-based fuzzy rough sets,” Expert Syst. With Appl., vol. 249, 2024, Art. no. 123633. \[19\] Z. Pawlak, “Rough sets,” Int. J. Comput. Inf. Sci., vol. 11, no. 5, pp. 341–356, 1982. \[20\] D. Dubois and H. Prade, “Rough fuzzy sets and fuzzy rough sets,” Int. J. Gen. Syst., vol. 17, no. 2-3, pp. 191–209, 1990. \[21\] A. M. Radzikowska and E. E. Kerre, “A comparative study of fuzzy rough sets,” Fuzzy Sets Syst., vol. 126, no. 2, pp. 137–155, 2002. \[22\] R. Jenson and Q. Shen, “Fuzzy-rough sets for descriptive dimensionality reductions,” in Proc. IEEE Int. Conf. Fuzzy Syst., 2002, pp. 29–34. \[23\] Q. Hu, L. Zhang, S. An, D. Zhang, and D. Yu, “On robust fuzzy rough set models,” IEEE Trans. Fuzzy Syst., vol. 20, no. 4, pp. 636–651, Aug. 2012. \[24\] S. An, Q. Hu, W. Pedrycz, P. Zhu, and E. C. Tsang, “Data-distribution aware fuzzy rough set model and its application to robust classification,” IEEE Trans. Cybern., vol. 46, no. 12, pp. 3073–3085, Dec. 2016. \[25\] W. Ding, W. Pedrycz, I. Triguero, Z. Cao, and C.-T. Lin, “Multigranulation supertrust model for attribute reduction,” IEEE Trans. Fuzzy Syst., vol. 29, no. 6, pp. 1395–1408, Jun. 2021. \[26\] J. Xu, B. Tang, H. He, and H. Man, “Semisupervised feature selection based on relevance and redundancy criteria,” IEEE Trans. Neural Netw. Learn. Syst., vol. 28, no. 9, pp. 1974–1984, Sep. 2017. \[27\] S. An, M. Zhang, C. Wang, and W. Ding, “Robust fuzzy rough approxi mations with KNN granules for semi-supervised feature selection,” Fuzzy Sets Syst., vol. 461, 2023, Art. no. 108476. \[28\] K. Liu, T. Li, X. Yang, H. Chen, J. Wang, and Z. Deng, “SemiFREE: Semisupervised feature selection with fuzzy relevance and redundancy,” IEEE Trans. Fuzzy Syst., vol. 31, no. 10, pp. 3384–3396, Oct. 2023. \[29\] J. Dai, W. Huang, W. Wang, and C. Zhang, “Semi-supervised attribute reduction based on label distribution and label irrelevance,” Inf. Fusion, vol. 100, 2023, Art. no. 101951. \[30\] Z. Yuan, H. Chen, T. Li, Z. Yu, B. Sang, and C. Luo, “Unsupervised attribute reduction for mixed data based on fuzzy rough sets,” Inf. Sci., vol. 572, pp. 67–87, 2021. \[31\] W. Xu, Y. Zhang, and Y. Qian, “A novel unsupervised feature selection for high-dimensional data based on FCM and k-nearest neighbor rough sets,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 6, pp. 10889–10898, Jun. 2025. \[32\] D. Chen and Y. Yang, “Attribute reduction for heterogeneous data based on the combination of classical and fuzzy rough set models,” IEEE Trans. Fuzzy Syst., vol. 22, no. 5, pp. 1325–1334, Oct. 2014. \[33\] P. Zhang, T. Li, Z. Yuan, C. Luo, K. Liu, and X. Yang, “Heteroge neous feature selection based on neighborhood combination entropy,” IEEE Trans. Neural Netw. Learn. Syst., vol. 35, no. 3, pp. 3514–3527, Mar. 2024. \[34\] J. Dai, Z. Zhu, M. Li, X. Zou, and C. Zhang, “Attribute reduction for het erogeneous data based on monotonic relative neighborhood granularity,” Int. J. Approx. Reason., vol. 170, 2024, Art. no. 109210. \[35\] G. Zhang, J. Hu, J. Yang, and P. Zhang, “Interactive streaming feature selection based on neighborhood rough sets,” Eng. Appl. Artif. Intell., vol. 139, 2025, Art. no. 109479. \[36\] C. Wang, M. Shao, Q. He, Y. Qian, and Y. Qi, “Feature subset selection based on fuzzy neighborhood rough sets,” Knowl.-Based Syst., vol. 111, pp. 173–179, 2016. \[37\] L. Sun, L. Wang, W. Ding, Y. Qian, and J. Xu, “Feature selection using fuzzy neighborhood entropy-based uncertainty measures for fuzzy neigh borhood multigranulation rough sets,” IEEE Trans. Fuzzy Syst., vol. 29, no. 1, pp. 19–33, Jan. 2021. \[38\] C. Wang et al., “A fitting model for feature selection with fuzzy rough sets,” IEEE Trans. Fuzzy Syst., vol. 25, no. 4, pp. 741–753, Aug. 2017. \[39\] S. An, Q. Hu, and C. Wang, “Probability granular distance-based fuzzy rough set model,” Appl. Soft Comput., vol. 102, 2021, Art. no. 107064. \[40\] A. Tan, W.-Z. Wu, Y. Qian, J. Liang, J. Chen, and J. Li, “Intuitionistic fuzzy rough set-based granular structures and attribute subset selection,” IEEE Trans. Fuzzy Syst., vol. 27, no. 3, pp. 527–539, Mar. 2019. \[41\] W. Pedrycz, “Granular computing: An introduction,” in Proc. Joint 9th IFSA World Congr. 20th NAFIPS Int. Conf. (Cat. No. 01TH8569), 2001, vol. 3, pp. 1349–1354. \[42\] Y. Chen, W. Ding, H. Ju, J. Huang, and T. Yin, “Cascaded two-stage feature clustering and selection via separability and consistency in fuzzy decision systems,” IEEE Trans. Fuzzy Syst., vol. 32, no. 9, pp. 5320–5333, Sep. 2024. \[43\] X. Cao, X. Yang, S. Xia, G. Wang, and T. Li, “Open continual feature selection via granular-ball knowledge transfer,” IEEE Trans. Knowl. Data Eng., vol. 36, no. 12, pp. 8967–8980, Dec. 2024. \[44\] X. Su, Z. Yuan, B. Chen, D. Peng, H. Chen, and Y. Chen, “Detecting anomalies with granular-ball fuzzy rough sets,” Inf. Sci., vol. 678, 2024, Art. no. 121016. \[45\] W. Ye and W. Xu, “Innovative multi-granularity granular-balls rough set for feature selection: Driving generalized multi-granularity rough set evo lution with zentropy integration,” Inf. Sci., vol. 718, 2025, Art. no. 122411. \[46\] J. Yang et al., “A robust three-way classifier with shadowed granular balls based on justifiable granularity,” IEEE Trans. Neural Netw. Learn. Syst., vol. 36, no. 9, pp. 16534–16548, Sep. 2025. \[47\] J. Yang et al., “Constructing three-way decision with fuzzy granular-ball rough sets based on uncertainty invariance,” IEEE Trans. Fuzzy Syst., vol. 33, no. 6, pp. 1781–1792, Jun. 2025. \[48\] J. Yang et al., “CS3W-GBG: A cost-sensitive three-way granular-ball gen eration method,” IEEE Trans. Fuzzy Syst., vol. 33, no. 10, pp. 3681–3694, Oct. 2025. \[49\] L. Sun, H. Liang, W. Ding, and J. Xu, “Granular ball fuzzy neigh borhood rough sets-based feature selection via multiobjective mayfly optimization,” IEEE Trans. Fuzzy Syst., vol. 32, no. 11, pp. 6112–6124, Nov. 2024. \[50\] L. Sun, W. Du, W. Ding, Q. Long, and J. Xu, “Granular ball-based fuzzy multineighborhood rough set for feature selection via label enhancement,” Eng. Appl. Artif. Intell., vol. 145, 2025, Art. no. 110191. \[51\] N. Zhou, S. Liao, H. Chen, W. Ding, and Y. Lu, “Semi-supervised feature selection with multi-scale fuzzy information fusion: From both global and local perspectives,” IEEE Trans. Fuzzy Syst., vol. 33, no. 6, pp. 1825–1839, Jun. 2025.

Authorized licensed use limited to: Hong Kong Baptist University. Downloaded on December 09,2026 at 06:15:20 UTC from IEEE Xplore. Restrictions apply.

