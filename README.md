# Spec2Detect

Anonymous source for the ICAPS paper *Spec2Detect: Deployment-Aware STL Construction and Monitor Preparation*. This folder is the **main-result code** only: STL monitors, the ALBI construction loop used for Table 3, and the Table 2 executives. Datasets are not included. HAI test4 and test5 stay sealed.


Spec2Detect builds a calibrated past-time STL monitor on frozen group scores, stores a deployment contract 
(sensors, shared payload, quality, valid history), and prepares a spare beside the primary so monitoring can 
continue after sensor loss. Numerical tools own windows, thresholds, memory, and gates. FIFO or an LLM may only 
pick a listed edit. Streaming uses no LLM and no future outage times




![Figure 1](figures/figure1.png)

