"""
Naivebayes  (second algorithm)
----------

input databet  -> probability  -> prediction

Probability
-----------

An event likely to be happen

Types
-----

> Marginal probability
> Joint probability
> Conditional probability

===============================================================================================================================================

> Marginal probability(prior,simple)
  --------------------

  Probability of occuring a single event

coin >>> head,tail
p(head)  >> total number of possible outcome / total number of ountcomes
1/2  -> 0.5
p(tail) >> 1/2 >> 0.5

================================================================================================================================================

> Joint probability
  -----------------

  To get the probability of two events happening together

total students = 10
likes python = 6  # A
likes Django = 4    #B
likes python and Django = 5

P(A)  = 6/10    P(B)  = 4/10

P(A  B)  = 5/10 => 0.5
p of (A and B)
there is 50% chance that students fit both criteria

================================================================================================================================================

> Conditional probability(*)
  -----------------------
  
  The likelyhood of event occuring given that another event already occured

total number of students = 10
students likes python = 10  # A
among these A students who like django = 5
P(B|A) = 5/10 => 0.5
P of(B given A)

P(B|A) = P(B^A) / P(A)

==================================================================================================================================================

Equation
--------

P(class|features) = P(class) * P(feature_1 | class) * P(feature_2 | class )
                    ------------------------------------------------------
                                      P(features)
                                      
===================================================================================================================================================







"""