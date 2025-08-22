library(dplyr)
library(stringr)
library(tidyr)
library(lme4)
library(lmerTest)
library(multilevelTools)

install.packages("texreg")
library("texreg")

####################
## ITALIAN Results
####################

alb = read.csv("../ResultsDataITA/bert_uncased_L-12_H-768_A-12_italian_alb3rt0_results.csv")
gep = read.csv("../ResultsDataITA/geppetto_results.csv")
umb = read.csv("../ResultsDataITA/umberto-commoncrawl-cased-v1_results.csv")
bertIT = read.csv("../ResultsDataITA/bert-base-multilingual-cased_results.csv")
xlmIT = read.csv("../ResultsDataITA/xlm-mlm-17-1280_results.csv")
robIT = read.csv("../ResultsDataITA/xlm-roberta-large_results.csv")


alb_model <- lmer(data=alb,
                      surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                      control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(alb_model)

gep_model <- lmer(data=gep,
                      surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                      control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(gep_model)

umb_model <- lmer(data=umb,
                     surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                     control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(umb_model)

bert_modelITA <- lmer(data=bertIT,
                    surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                    control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_modelITA)

xlm_modelITA <- lmer(data=xlmIT,
                   surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(xlm_modelITA)

rob_modelITA <- lmer(data=robIT,
                   surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(rob_modelITA)

# To get Latex Table
# texreg(umb_model, include.se = T, single.row = T, include.pvalues = T)
####################
# ENGLISH Exp1 Results
####################

bert1 =read.csv("../ResultsDataEN/bert-base-multilingual-cased_results.csv")
bert_base1 = read.csv("../ResultsDataEN/bert-base-uncased_results.csv")
gpt2_1 = read.csv("../ResultsDataEN/gpt2_results.csv")
xlm1 =read.csv("../ResultsDataEN/xlm-mlm-17-1280_results.csv")
rob1 =read.csv("../ResultsDataEN/xlm-roberta-large_results.csv")

bert_model1 <- lmer(data=bert1,
                   surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_model1)

bert_base_model1 <- lmer(data=bert_base1,
                    surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                    control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_base_model1)

gpt2_1_model <- lmer(data=gpt2_1,
                    surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                    control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(gpt2_1_model)

bert_model1 <- lmer(data=bert1,
                    surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                    control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_model1)

xlm_model1 <- lmer(data=xlm1,
                   surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(xlm_model1)

rob_model1 <- lmer(data=rob1,
                   surprisal ~  verb + human_attachment + verb*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(rob_model1)

texreg(bert_base_model1, include.se = T, single.row = T, include.pvalues = T)
# texreg(gpt2_1_model, include.se = T, single.row = T, include.pvalues = T)

################
# ENGLISH Experiment 2
################

bert2 =read.csv("../ResultsDataEN2/bert-base-multilingual-cased_results.csv")
bert_base2 = read.csv("../ResultsDataEN2/bert-base-uncased_results.csv")
gpt2_2 = read.csv("../ResultsDataEN2/gpt2_results.csv")
xlm2 =read.csv("../ResultsDataEN2/xlm-mlm-17-1280_results.csv")
rob2 =read.csv("../ResultsDataEN2/xlm-roberta-large_results.csv")

bert_model2 <- lmer(data=bert2,
                    surprisal ~  clause + human_attachment + clause*human_attachment + (1| set),
                    control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_model2)

bert_base_model2 <- lmer(data=bert_base2,
                         surprisal ~  clause + human_attachment + clause*human_attachment + (1| set),
                         control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(bert_base_model2)

gpt2_2_model <- lmer(data=gpt2_2,
                     surprisal ~  clause + human_attachment + clause*human_attachment + (1| set),
                     control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(gpt2_2_model)

xlm_model2 <- lmer(data=xlm2,
                   surprisal ~  clause + human_attachment + clause*human_attachment + (1| set),
                   control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))
summary(xlm_model2)

rob_model2 <- lmer(data=rob2,
surprisal ~  clause + human_attachment + clause*human_attachment + (1| set),
control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=2e5)))

summary(rob_model2)

# texreg(bert_base_model2, include.se = T, single.row = T, include.pvalues = T)
# texreg(gpt2_1_model2, include.se = T, single.row = T, include.pvalues = T)
