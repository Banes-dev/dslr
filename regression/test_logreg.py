Y = P(x) = (e**(b0 + b1 * x)) / (1 + e**(b0 + b1 * x))

#Cotes, cotes logarithmiques et rapport des cotes
# = fonction logit

#Logarithmes de cote
#Soit p(x) la probabilité d’un résultat. Ensuite, les cotes de x sont définies comme suit :
odds(x) = p(x) / (1 - p(x))
#logit    entre [0, 1]
log(p(x) / (1 - p(x))) = b0 + b1 * x1

p(x) / (1 - p(x)) = e**(b0 + b1 * x1)

# fonction sigmoide
p(x) = (e**(b0 + b1 * x1)) / (1 + e**(b0 + b1 * x1)) =  1 / (1 + (e**-(b0 + b1 * x1)))



#Coefficients de la régression logistique

#Notre logarithme de cote de y=approval serait y=b0+b1*x1




#Estimations du maximum de vraisemblance (MLE)




## vecteur gradient
D(a) = (Oj) / (Oa) 
# taux d'apprentissage    n = learning rate
a ** (t + 1) = a ** t * n * D(a)




/////// m = learning rate

J(O) = - (1 / m) * S (y**2 * log(hO(x**2)) + (1 - y**2) * log(1 - hO(x**2)))

hO(x) = g(O**t * x)

g(z) = 1 / (1 + e ** -z)

Q / (QOj) * J(O) = (1 / m) * S (hO(x**2) - y**2)*xj ** 2 

