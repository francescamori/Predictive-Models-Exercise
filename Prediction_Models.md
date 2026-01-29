Predictive Models Assignment (A.Y. 23/24)
================
Francesca Mori
2024-03-27

- <a href="#motorcycle-data" id="toc-motorcycle-data">Motorcycle Data</a>
- <a href="#a-modelo-paramétrico" id="toc-a-modelo-paramétrico">A. Modelo
  Paramétrico</a>
- <a href="#b-mínimos-cuadrados-regularizados"
  id="toc-b-mínimos-cuadrados-regularizados">B. Mínimos Cuadrados
  Regularizados</a>
- <a href="#predicción-extra-muestral"
  id="toc-predicción-extra-muestral">Predicción extra-muestral</a>

## Motorcycle Data

El conjunto de datos “mcycle” proviene de algunos experimentos
realizados mediante simulaciones de motocicletas. Contiene una columna
de instantes de tiempo y una columna de medidas de aceleraciónes en esos
istantes. Queremos analizar estos datos, utilizando diferentes modelos
predictivos paramétricos.

``` r
library(MASS)
data(mcycle)
names(mcycle)
```

    ## [1] "times" "accel"

``` r
mydata<-data.frame(x=mcycle$times, y=mcycle$accel)
maxdegree<-20
plot(mydata)
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-1-1.png)<!-- -->

## A. Modelo Paramétrico

Determinamos un polinomio de orden $m$ que se ajuste bien a estos datos.
Para determinar el orden $m$ adecuado, usamos la Validación Cruzada y el
criterio AIC.

Empezamos por la Validación Cruzada.

``` r
require(boot)
```

    ## Caricamento del pacchetto richiesto: boot

``` r
medida.cv_random <- rep(NA,maxdegree)

for (grado in 1:maxdegree)  
{
  medida.cv_random[grado] <- cv.glm(mydata, glm(y ~ poly(x, grado), data = mydata), K = 10)$delta[2]
}
    
plot(medida.cv_random,type = 'b')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

``` r
gr.cv<-which.min(medida.cv_random)
gr.cv
```

    ## [1] 15

``` r
opt.cv<-min(medida.cv_random)
opt.cv
```

    ## [1] 661.6082

Si volvemos a ejecutar este código otra vez, van salir resultados
distintos, porque la formación de los $K$ bloques se realiza de forma
aleatoria. El valor $opt.cv$ es el mínimo valor de la variable
$medida.vc$, y el valor $gr.cv$ es su índice (su ubicación). Entonces
consideramos $m=gr.cv$

Ahora aplicamos el criterio AIC.

``` r
require(stats4)
```

    ## Caricamento del pacchetto richiesto: stats4

``` r
medida.aic <- matrix(NA, nrow=maxdegree ,ncol=1, dimnames=list(NULL,"AIC"))


for (deg in 1:maxdegree)
{
  fit <-  glm(y ~ poly(x, deg), data = mydata)
      medida.aic[deg] <- AIC(fit)
}

gr.aic<-which.min(medida.aic)
gr.aic
```

    ## [1] 12

``` r
opt.aic<-min(medida.aic)
opt.aic
```

    ## [1] 1222.002

El valor $opt.aic$ (=1222) es el mínimo valor de la variable
$medida.aic$, y el valor $gr.aic$ (=12) es su índice. Entonces
consideramos $m=gr.aic=12$.

Representamos gráficamente los dos ajustes:

``` r
plot(mydata$x,mydata$y,main="modelo predictivo")
lines(mydata$x, predict(glm( y ~ poly(x, gr.cv), data = mydata)), col='green')
lines(mydata$x, predict(glm( y ~ poly(x, gr.aic), data = mydata)), col='red')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

Al final, comparamos los Errores Cuadráticos Medios de ambos modelos:

``` r
y.cv <- (predict(glm( y ~ poly(x, gr.cv), data = mydata)))
cuadr.cv <- (mydata$y-y.cv)^2
ecm.cv <- (sum(cuadr.cv))/length(mydata$y)
print(c("ECM por validación cruzada:", round(ecm.cv,2)))
```

    ## [1] "ECM por validación cruzada:" "461.05"

``` r
y.aic <- (predict(glm( y ~ poly(x, gr.aic), data = mydata)))
cuadr.aic <- (mydata$y-y.aic)^2
ecm.aic <- (sum(cuadr.aic))/length(mydata$y)
print(c("ECM por AIC:", round(ecm.aic,2)))
```

    ## [1] "ECM por AIC:" "463.86"

El ECM por validación cruzada puede salir menor o mayor que el ECM por
AIC, porque su valor depende del valor de $m=gr.cv$.

### Reproducibilidad/Reproducibility

Si usamos la orden `set.seed( )`, podemos garantizar la reproducibilidad
de los resultados. Por ejemplo, si asignamos mi NIP, siempre van a salir
$opt.cv=629.30$ y $gr.cv=14$. Si vamos a comparar los ECM otra vez, en
este caso el ECM por Validación Cruzada sale menor que el ECM por AIC.

``` r
# asigno mi NIP a esta variable:
miNIP<- 905142
require(boot)
set.seed(miNIP)
medida.cv <- rep(NA,maxdegree)

for ( grado in 1:maxdegree )  
{
  medida.cv[grado] <- cv.glm(mydata, glm(y ~ poly(x, grado), data = mydata), K = 10)$delta[2]
}
    
plot(medida.cv,type = 'b')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-6-1.png)<!-- -->

``` r
gr.cv<-which.min(medida.cv)
gr.cv
```

    ## [1] 14

``` r
opt.cv<-min(medida.cv)
opt.cv
```

    ## [1] 629.3026

``` r
y.cv <- (predict(glm( y ~ poly(x, gr.cv), data = mydata)))
cuadr.cv <- (mydata$y-y.cv)^2
ecm.cv <- (sum(cuadr.cv))/length(mydata$y)
print(c("ECM por validación cruzada:", round(ecm.cv,2)))
```

    ## [1] "ECM por validación cruzada:" "461.97"

### Ampliando los Polinomios/Expanding Polynomials

Podemos ampliar el conjunto de funciones base a la hora de plantear un
ajuste.

La siguiente función es denominada de “rectificación lineal”, y
selecciona el valor máximo entre $Xi-c$ y $0$, dados un vector $X$ y un
valor real c. Si c no está asignado, se pone c=0.

``` r
ReLu<-function(x,c=0) #si assegna un valore iniziale nel caso in cui non venga dato
  {
  pmax(x-c,0)
  }
```

Ejemplo:

``` r
ReLu(-5:5, 3)
```

    ##  [1] 0 0 0 0 0 0 0 0 0 1 2

Vamos a usar la función `ReLu(x,c)` combinada con la función `poly` para
obtener un modelo más parsimonioso. El comportamiento de esta función
puede servir para simplificar la parte inicial del modelo, donde los
datos presentan poca variabilidad y una aceleración casi nula en los
primeros instantes, antes de la fase de desaceleración debida al
impacto.

Tenemos que fijar o seleccionar dos parámetros (el grado del polimonio
$m$ y `c`) y vamos a seleccionarlos por Validación Cruzada.

### ajuste de `c` / tuning `c` value

Fijamos un valor de $m$ (=5) y obtenemos el valor óptimo de $c$ por CV.

``` r
require(boot)
set.seed(miNIP)
cvalues<-seq(10,30,0.5)
grado<- 5
medida <- rep(NA,length(cvalues))
for ( c in cvalues )  
{
medida[match(c,cvalues)] <- cv.glm(mydata, glm(y ~ ReLu(x,c)+poly(x,grado), data=mydata ), K=5)$delta[2]
}
    
plot(medida,type = 'b')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-9-1.png)<!-- -->

``` r
opt.c1<-min(medida)
opt.c1
```

    ## [1] 615.8934

``` r
c1.cv<-which.min(medida)
c1.cv
```

    ## [1] 23

``` r
c1.mejor<-cvalues[c1.cv]
c1.mejor
```

    ## [1] 21

Salen los valores $opt.c1=615.89$ y $c1.cv=23$, que tienen como valor
correspondiente $c1.mejor=21$.

Ahora resumimos el modelo que hemos obtenido, comparando su gráfico con
los datos iniciales y calculando su ECM.

``` r
# Gráfico
plot(mydata$x,mydata$y,main="modelo predictivo")
lines(mydata$x, predict(glm( y ~ ReLu(x,c1.mejor)+poly(x,5), data = mydata)), col='green')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-10-1.png)<!-- -->

``` r
# ECM
y.c1 <- (predict(glm( y ~ ReLu(x,c1.mejor)+poly(x,grado), data = mydata)))
cuadr.c1 <- (mydata$y-y.c1)^2
ecm.c1 <- (sum(cuadr.c1))/length(mydata$y)
print(c("ECM por ReLu+poly:", round(ecm.c1,2)))
```

    ## [1] "ECM por ReLu+poly:" "564.99"

Presentamos el valor del error de predicción estimado por CV de este
modelo último y del primer modelo polinómico que hemos ajustado con m
seleccionado por CV. El error de predicción del último modelo sale menor
que el error de predicción del primer modelo.

``` r
print(c("error de predicción estimado del primer modelo =",round(opt.cv, 1)))
```

    ## [1] "error de predicción estimado del primer modelo ="
    ## [2] "629.3"

``` r
print(c("error de predicción estimado del último modelo =",round(opt.c1, 1)))
```

    ## [1] "error de predicción estimado del último modelo ="
    ## [2] "615.9"

Los resultados obtenidos no son muy alentadores. Escribimos una formula
donde la función `ReLu(times,c)` interactúe con la función
`poly(times,5)`: `-1+ReLu(times,c)*poly(times,5)`. Volvemos a
seleccionar `c` por CV.

``` r
require(boot)
set.seed(miNIP)
cvalues<-seq(10,30,0.5)
grado<- 5
medida <- rep(NA,length(cvalues))
for ( c in cvalues )  
{
  medida[match(c,cvalues)] <- cv.glm(mydata, glm(y ~ -1+ReLu(x,c)*poly(x,grado), data=mydata ), K=5)$delta[2]
}
    
plot(medida,type = 'b')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-12-1.png)<!-- -->

``` r
opt.c<-min(medida)
opt.c
```

    ## [1] 562.832

``` r
c.cv<-which.min(medida)
c.cv
```

    ## [1] 19

``` r
c.mejor<-cvalues[c.cv]
c.mejor
```

    ## [1] 19

Salen los valores $opt.c=562.83$ y $c.cv=19$, que tienen como valor
correspondiente $c.mejor=19$.

Resumimos el modelo que hemos obtenido, comparando su gráfico con los
datos iniciales y calculando su ECM (=507.34).

``` r
## Gráfico de este modelo
plot(mydata$x,mydata$y,main="modelo predictivo")
lines(mydata$x, predict(glm( y ~ -1+ReLu(x,c.mejor)*poly(x,5), data = mydata)), col='green')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-13-1.png)<!-- -->

``` r
## ECM de este modelo
y.c <- (predict(glm( y ~ -1+ReLu(x,c.mejor)*poly(x,grado), data = mydata)))
cuadr.c <- (mydata$y-y.c)^2
ecm.c <- (sum(cuadr.c))/length(mydata$y)
print(c("ECM por -1+ReLu*poly:", round(ecm.c,2)))
```

    ## [1] "ECM por -1+ReLu*poly:" "507.34"

Comparamos el ajuste que hemos obtenido ahora con el que hemos obtenido
en el primer apartado. El error de predicción del último modelo sale
menor que el error de predicción del primer modelo.

``` r
print(c("error de predicción estimado del primer modelo =", round(opt.cv,2)))
```

    ## [1] "error de predicción estimado del primer modelo ="
    ## [2] "629.3"

``` r
print(c("error de predicción estimado del último modelo =", round(opt.c,2)))
```

    ## [1] "error de predicción estimado del último modelo ="
    ## [2] "562.83"

### Tarea Voluntaria

Vamos a seleccionar la mejor combinación de $c$ y $m$ por CV conjunta.

``` r
require(boot)
set.seed(miNIP)
cvalues<-seq(10,30,1)
maxdegree<-20
medida <- matrix(NA, nrow = maxdegree, ncol = length(cvalues))

for (m in 1:maxdegree)
{
  for (c in cvalues)
  {
    medida[m, match(c,cvalues)] <- cv.glm(mydata, glm(y ~ -1+ReLu(x,c)*poly(x,m), data=mydata), K=5)$delta[2]
  }
}
```

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning: glm.fit: l'algoritmo non converge

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

    ## Warning in predict.lm(object, newdata, se.fit, scale = 1, type = if (type == :
    ## previsione da una stima non a rango pieno può essere non corretta

``` r
print(medida)
```

    ##               [,1]         [,2]         [,3]         [,4]         [,5]
    ##  [1,] 2.141653e+03 2.213000e+03 2.160843e+03 2.271235e+03 2.283442e+03
    ##  [2,] 1.539919e+03 1.516018e+03 1.607602e+03 1.527636e+03 1.549346e+03
    ##  [3,] 1.178635e+03 1.109190e+03 9.285135e+02 8.997885e+02 8.359831e+02
    ##  [4,] 1.237925e+03 1.090064e+03 9.170441e+02 7.539366e+02 7.051007e+02
    ##  [5,] 9.819228e+02 1.018461e+03 8.552648e+02 8.329323e+02 7.793266e+02
    ##  [6,] 6.897870e+02 5.958850e+02 6.287874e+02 7.253028e+02 6.278840e+02
    ##  [7,] 9.335573e+02 7.313560e+02 5.894557e+02 6.704596e+02 6.133258e+02
    ##  [8,] 1.001136e+03 8.107938e+02 1.745049e+03 6.743694e+02 1.532067e+03
    ##  [9,] 7.698478e+02 3.616242e+04 1.086879e+03 9.835609e+02 5.819567e+02
    ## [10,] 5.350353e+02 2.546860e+03 6.811415e+03 7.622695e+02 1.753413e+03
    ## [11,] 2.558339e+04 1.973664e+03 4.019563e+03 6.624534e+02 5.511726e+02
    ## [12,] 7.700885e+11 1.105852e+04 2.720593e+03 2.795804e+05 1.568630e+03
    ## [13,] 5.854963e+04 3.189494e+07 2.455757e+05 1.088781e+06 8.967671e+02
    ## [14,] 8.839313e+17 6.518208e+08 2.861844e+06 8.225005e+06 9.252991e+05
    ## [15,] 3.175904e+13 2.676873e+07 8.117380e+10 3.991248e+05 2.634083e+09
    ## [16,] 3.069414e+14 3.401916e+08 3.382658e+08 5.121197e+13 1.514535e+06
    ## [17,] 6.390519e+19 9.293120e+09 9.385229e+08 2.244718e+10 3.473978e+07
    ## [18,] 3.196344e+13 1.259216e+16 5.191481e+07 5.229923e+07 1.938632e+07
    ## [19,] 8.577709e+15 4.335816e+10 4.699437e+14 6.159985e+10 2.460223e+11
    ## [20,] 1.179590e+16 8.249453e+13 2.086582e+09 7.088607e+11 5.972884e+11
    ##               [,6]         [,7]         [,8]         [,9]        [,10]
    ##  [1,] 2.387491e+03 2.496545e+03 2.521261e+03 2.540005e+03 2.573168e+03
    ##  [2,] 1.673633e+03 1.632018e+03 1.605697e+03 1.552958e+03 1.482145e+03
    ##  [3,] 8.786847e+02 9.228868e+02 9.463042e+02 9.696427e+02 8.858130e+02
    ##  [4,] 7.120559e+02 5.913741e+02 6.548806e+02 6.438926e+02 6.626347e+02
    ##  [5,] 7.577693e+02 6.166526e+02 6.152299e+02 6.201635e+02 6.460764e+02
    ##  [6,] 7.816894e+02 9.903358e+02 7.292562e+02 6.490587e+02 7.416030e+02
    ##  [7,] 5.655461e+02 5.459372e+02 8.751657e+02 9.053448e+02 8.517852e+02
    ##  [8,] 1.377396e+03 1.589548e+03 7.309497e+02 5.250407e+02 2.197626e+03
    ##  [9,] 5.609741e+02 6.325554e+02 8.737649e+02 7.677991e+02 6.393559e+02
    ## [10,] 1.960789e+03 1.755280e+03 3.780639e+03 5.365624e+02 8.178927e+02
    ## [11,] 6.978895e+04 9.891682e+02 2.123084e+03 6.989152e+02 1.044814e+03
    ## [12,] 6.350383e+02 4.123888e+03 3.019317e+03 1.210840e+03 8.913909e+03
    ## [13,] 6.302183e+05 1.285551e+04 4.517888e+04 4.290203e+03 2.209581e+06
    ## [14,] 3.669592e+08 1.741805e+07 2.673493e+06 3.219427e+04 1.417298e+05
    ## [15,] 5.406733e+05 3.579542e+06 1.890888e+06 7.656647e+05 1.138231e+05
    ## [16,] 8.099854e+07 3.151196e+04 1.234048e+06 4.588173e+11 2.028960e+05
    ## [17,] 5.940363e+11 6.559740e+05 7.724704e+06 1.760972e+05 2.251113e+09
    ## [18,] 8.449065e+07 3.770277e+09 5.832473e+07 5.625606e+06 3.710381e+07
    ## [19,] 1.654562e+11 2.227393e+10 1.460110e+08 1.084754e+07 4.339294e+09
    ## [20,] 5.022262e+11 9.131727e+08 3.670002e+08 2.802619e+10 3.127538e+09
    ##              [,11]        [,12]        [,13]        [,14]        [,15]
    ##  [1,] 2.582318e+03 2.713432e+03 2.590880e+03 2.603716e+03 2.639946e+03
    ##  [2,] 1.438048e+03 1.303295e+03 1.250658e+03 1.199158e+03 1.103907e+03
    ##  [3,] 8.164541e+02 7.166324e+02 6.593380e+02 5.994991e+02 6.548845e+02
    ##  [4,] 6.737675e+02 6.654897e+02 6.197835e+02 5.902676e+02 6.575633e+02
    ##  [5,] 5.757792e+02 6.040282e+02 6.702334e+02 5.869434e+02 6.000336e+02
    ##  [6,] 5.525826e+02 5.523276e+02 5.595571e+02 6.588743e+02 7.395403e+02
    ##  [7,] 6.418949e+02 7.502797e+02 7.362980e+02 8.236902e+02 1.383741e+03
    ##  [8,] 5.896443e+02 5.837393e+02 5.404701e+02 5.227658e+02 5.733495e+02
    ##  [9,] 8.086954e+02 4.136214e+03 7.370115e+02 2.008361e+03 7.074872e+03
    ## [10,] 5.903710e+03 5.341374e+02 1.911510e+03 7.567541e+03 1.414903e+05
    ## [11,] 1.693176e+03 9.351269e+02 6.623607e+02 1.018701e+04 1.524214e+04
    ## [12,] 1.912563e+04 7.558248e+03 1.751711e+04 1.214934e+05 1.779366e+04
    ## [13,] 1.073964e+05 7.105886e+04 6.627874e+06 9.488575e+04 1.526233e+06
    ## [14,] 1.983161e+07 2.261079e+05 2.456287e+05 4.627948e+05 2.156453e+04
    ## [15,] 5.840801e+05 6.302242e+05 7.677691e+05 9.511966e+11 3.603277e+07
    ## [16,] 9.224111e+09 5.075039e+06 2.491757e+05 1.510477e+07 1.045490e+08
    ## [17,] 3.324558e+09 6.708938e+07 1.347792e+11 7.763555e+10 6.476118e+07
    ## [18,] 7.733177e+09 7.017578e+09 4.570560e+09 1.252418e+08 1.380490e+08
    ## [19,] 8.463600e+08 1.006864e+11 2.029083e+10 5.305354e+10 4.212551e+11
    ## [20,] 2.462393e+11 6.581413e+13 8.331631e+09 2.963240e+13 2.902486e+12
    ##              [,16]        [,17]        [,18]        [,19]        [,20]
    ##  [1,] 2.651857e+03 2.635610e+03 2.630467e+03 2.704285e+03 2.597019e+03
    ##  [2,] 1.143014e+03 1.187731e+03 1.255494e+03 1.342039e+03 1.353998e+03
    ##  [3,] 8.023899e+02 9.966757e+02 1.186792e+03 1.300636e+03 1.309441e+03
    ##  [4,] 7.416290e+02 7.811642e+02 8.007704e+02 8.198849e+02 7.980785e+02
    ##  [5,] 6.207781e+02 5.888497e+02 5.820170e+02 8.258836e+02 6.871729e+02
    ##  [6,] 9.906229e+02 1.141417e+03 6.437724e+02 9.205270e+02 8.634734e+02
    ##  [7,] 1.195146e+03 7.226859e+02 6.747639e+02 1.208019e+03 1.093838e+03
    ##  [8,] 1.009698e+03 5.917324e+04 1.844794e+03 1.410487e+03 7.118570e+02
    ##  [9,] 1.218602e+03 1.721671e+03 8.264503e+02 1.017006e+05 1.609696e+05
    ## [10,] 7.166690e+03 2.282113e+03 3.086712e+03 8.120017e+02 2.849553e+04
    ## [11,] 6.712770e+02 5.501619e+04 6.687347e+04 5.117820e+04 5.233907e+06
    ## [12,] 6.701068e+07 2.392817e+05 1.030919e+06 3.213832e+04 1.765514e+04
    ## [13,] 2.374803e+05 1.636560e+05 1.385137e+09 6.602747e+04 1.299589e+08
    ## [14,] 3.021929e+06 7.407581e+05 1.161280e+06 3.302831e+05 4.651682e+06
    ## [15,] 3.996744e+07 1.829443e+06 2.169537e+08 1.973253e+06 7.977233e+05
    ## [16,] 8.112232e+06 3.544755e+07 1.488487e+07 6.283982e+05 6.154658e+08
    ## [17,] 1.754574e+09 1.273094e+07 5.941782e+08 1.596933e+08 9.611836e+14
    ## [18,] 3.951037e+10 6.972044e+16 2.168052e+12 3.045472e+10 3.053050e+11
    ## [19,] 2.667918e+12 2.344219e+10 8.540985e+10 5.838027e+13 1.011462e+10
    ## [20,] 1.312998e+15 8.523601e+13 3.765852e+11 4.972321e+13 2.375900e+14
    ##              [,21]
    ##  [1,] 2.633209e+03
    ##  [2,] 1.406821e+03
    ##  [3,] 1.428592e+03
    ##  [4,] 8.385932e+02
    ##  [5,] 7.769061e+02
    ##  [6,] 6.562591e+02
    ##  [7,] 1.131824e+03
    ##  [8,] 7.323503e+02
    ##  [9,] 6.465588e+04
    ## [10,] 5.706228e+03
    ## [11,] 2.336307e+09
    ## [12,] 1.975309e+08
    ## [13,] 9.163928e+05
    ## [14,] 3.524772e+12
    ## [15,] 1.334080e+07
    ## [16,] 9.796690e+13
    ## [17,] 1.753330e+10
    ## [18,] 2.445300e+12
    ## [19,] 5.404866e+14
    ## [20,] 1.140257e+12

``` r
minimo<-min(medida)
minimo
```

    ## [1] 522.7658

``` r
indice_minimo <- which.min(medida)

m <- (indice_minimo - 1) %% nrow(medida) + 1
m
```

    ## [1] 8

``` r
columna <- (indice_minimo - 1) %/% nrow(medida) + 1
columna
```

    ## [1] 14

``` r
c<-cvalues[columna]
c
```

    ## [1] 23

Salen $m=8$ y $c=23$.

Ahora hacemos un resumen del modelo:

``` r
## Gráfico de este modelo
plot(mydata$x,mydata$y,main="modelo predictivo")
lines(mydata$x, predict(glm( y ~ -1+ReLu(x,c)*poly(x,m), data = mydata)), col='green')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-16-1.png)<!-- -->

``` r
## ECM de este modelo
y.c <- (predict(glm( y ~ -1+ReLu(x,c)*poly(x,m), data = mydata)))
cuadr.c <- (mydata$y-y.c)^2
ecm.c <- (sum(cuadr.c))/length(mydata$y)
print(c("ECM por -1+ReLu*poly:", round(ecm.c,2)))
```

    ## [1] "ECM por -1+ReLu*poly:" "447.81"

``` r
## Error de predicción estimado
print(c("error de predicción estimado de este modelo =", round(minimo, 1)))
```

    ## [1] "error de predicción estimado de este modelo ="
    ## [2] "522.8"

El ECM y el error de predicción estimado son los más pequeños, y el
gráfico representa bien los datos iniciales.

## B. Mínimos Cuadrados Regularizados

Si observamos el resumen de los modelos, notamos que algunos
coeficientes son bastante grandes.

Ahora vamos a aplicar la función de mínimos cuadrados regularizados de
tipo `lasso`: - al modelo base polinómico - al modelo que incorpora la
función `ReLu`. En ambos casos determinamos un valor de penalización
$\lambda$ sobre los coeficientes del modelo, de nuevo por CV.

Empezamos por el modelo base polinómico.

``` r
library(glmnet)
```

    ## Warning: il pacchetto 'glmnet' è stato creato con R versione 4.2.3

    ## Caricamento del pacchetto richiesto: Matrix

    ## Warning: il pacchetto 'Matrix' è stato creato con R versione 4.2.3

    ## Loaded glmnet 4.1-8

``` r
mm1<-model.matrix(y ~ poly(x,grado,raw=TRUE), data=mydata)
lasso1<- glmnet(mm1, mydata$y, alpha=1) #alpha=1 lasso  
```

    ## Warning: from glmnet C++ code (error code -85); Convergence for 85th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

``` r
print(lasso1)
```

    ## 
    ## Call:  glmnet(x = mm1, y = mydata$y, alpha = 1) 
    ## 
    ##    Df  %Dev  Lambda
    ## 1   0  0.00 16.6400
    ## 2   1  2.03 15.1700
    ## 3   1  3.71 13.8200
    ## 4   1  5.11 12.5900
    ## 5   1  6.28 11.4700
    ## 6   1  7.24 10.4500
    ## 7   1  8.04  9.5250
    ## 8   1  8.70  8.6790
    ## 9   1  9.26  7.9080
    ## 10  1  9.71  7.2050
    ## 11  1 10.09  6.5650
    ## 12  1 10.41  5.9820
    ## 13  1 10.67  5.4500
    ## 14  1 10.89  4.9660
    ## 15  1 11.07  4.5250
    ## 16  1 11.22  4.1230
    ## 17  1 11.35  3.7570
    ## 18  1 11.45  3.4230
    ## 19  1 11.54  3.1190
    ## 20  1 11.61  2.8420
    ## 21  1 11.67  2.5890
    ## 22  1 11.71  2.3590
    ## 23  1 11.76  2.1500
    ## 24  1 11.79  1.9590
    ## 25  1 11.82  1.7850
    ## 26  1 11.84  1.6260
    ## 27  1 11.86  1.4820
    ## 28  1 11.88  1.3500
    ## 29  1 11.89  1.2300
    ## 30  2 12.05  1.1210
    ## 31  2 12.25  1.0210
    ## 32  3 15.45  0.9306
    ## 33  3 18.19  0.8479
    ## 34  3 20.46  0.7726
    ## 35  3 22.35  0.7039
    ## 36  3 23.92  0.6414
    ## 37  3 25.22  0.5844
    ## 38  3 26.31  0.5325
    ## 39  3 27.21  0.4852
    ## 40  3 27.96  0.4421
    ## 41  3 28.58  0.4028
    ## 42  3 29.10  0.3670
    ## 43  3 29.52  0.3344
    ## 44  3 29.88  0.3047
    ## 45  3 30.18  0.2777
    ## 46  3 30.43  0.2530
    ## 47  3 30.63  0.2305
    ## 48  3 30.80  0.2100
    ## 49  3 30.95  0.1914
    ## 50  3 31.07  0.1744
    ## 51  3 31.16  0.1589
    ## 52  3 31.25  0.1448
    ## 53  3 31.32  0.1319
    ## 54  3 31.37  0.1202
    ## 55  4 31.42  0.1095
    ## 56  4 31.50  0.0998
    ## 57  4 32.12  0.0909
    ## 58  4 32.31  0.0828
    ## 59  3 32.71  0.0755
    ## 60  3 32.72  0.0688
    ## 61  3 32.74  0.0627
    ## 62  3 32.77  0.0571
    ## 63  3 32.79  0.0520
    ## 64  3 32.80  0.0474
    ## 65  3 32.82  0.0432
    ## 66  3 32.83  0.0394
    ## 67  4 32.84  0.0359
    ## 68  4 32.87  0.0327
    ## 69  4 33.22  0.0298
    ## 70  4 33.28  0.0271
    ## 71  4 33.44  0.0247
    ## 72  4 33.58  0.0225
    ## 73  4 33.69  0.0205
    ## 74  4 33.79  0.0187
    ## 75  4 33.88  0.0170
    ## 76  4 33.95  0.0155
    ## 77  4 34.01  0.0141
    ## 78  4 34.06  0.0129
    ## 79  4 34.11  0.0117
    ## 80  5 34.39  0.0107
    ## 81  5 34.60  0.0097
    ## 82  5 36.53  0.0089
    ## 83  4 37.16  0.0081
    ## 84  5 37.37  0.0074

``` r
plot(lasso1, xvar="lambda", label=TRUE)
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-17-1.png)<!-- -->

``` r
lasso1.cv<- cv.glmnet(mm1, mydata$y, alpha=1)
```

    ## Warning: from glmnet C++ code (error code -85); Convergence for 85th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -85); Convergence for 85th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -87); Convergence for 87th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -82); Convergence for 82th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -86); Convergence for 86th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -88); Convergence for 88th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -85); Convergence for 85th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -87); Convergence for 87th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -87); Convergence for 87th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

    ## Warning: from glmnet C++ code (error code -83); Convergence for 83th lambda
    ## value not reached after maxit=100000 iterations; solutions for larger lambdas
    ## returned

``` r
plot(lasso1.cv)
lasso1.cv$lambda.min
```

    ## [1] 0.007374658

``` r
lasso1.cv$lambda.1se
```

    ## [1] 0.3047218

``` r
abline(v=log(lasso1.cv$lambda.1se), lty=2, col=2)
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-17-2.png)<!-- -->

Este modelo no converge, entonces tenemos que adaptar el parámetro
$\lambda$ en la función glmnet:

``` r
library(glmnet)
mm1<-model.matrix(y ~ poly(x,grado,raw=TRUE), data=mydata)
s <- 10^seq(10, -2, length = 100)
lasso1<- glmnet(mm1, mydata$y, alpha=1, lambda = s)  
print(lasso1)
```

    ## 
    ## Call:  glmnet(x = mm1, y = mydata$y, alpha = 1, lambda = s) 
    ## 
    ##     Df  %Dev    Lambda
    ## 1    0  0.00 1.000e+10
    ## 2    0  0.00 7.565e+09
    ## 3    0  0.00 5.722e+09
    ## 4    0  0.00 4.329e+09
    ## 5    0  0.00 3.275e+09
    ## 6    0  0.00 2.477e+09
    ## 7    0  0.00 1.874e+09
    ## 8    0  0.00 1.417e+09
    ## 9    0  0.00 1.072e+09
    ## 10   0  0.00 8.111e+08
    ## 11   0  0.00 6.136e+08
    ## 12   0  0.00 4.642e+08
    ## 13   0  0.00 3.511e+08
    ## 14   0  0.00 2.656e+08
    ## 15   0  0.00 2.009e+08
    ## 16   0  0.00 1.520e+08
    ## 17   0  0.00 1.150e+08
    ## 18   0  0.00 8.697e+07
    ## 19   0  0.00 6.579e+07
    ## 20   0  0.00 4.977e+07
    ## 21   0  0.00 3.765e+07
    ## 22   0  0.00 2.848e+07
    ## 23   0  0.00 2.154e+07
    ## 24   0  0.00 1.630e+07
    ## 25   0  0.00 1.233e+07
    ## 26   0  0.00 9.326e+06
    ## 27   0  0.00 7.055e+06
    ## 28   0  0.00 5.337e+06
    ## 29   0  0.00 4.037e+06
    ## 30   0  0.00 3.054e+06
    ## 31   0  0.00 2.310e+06
    ## 32   0  0.00 1.748e+06
    ## 33   0  0.00 1.322e+06
    ## 34   0  0.00 1.000e+06
    ## 35   0  0.00 7.565e+05
    ## 36   0  0.00 5.722e+05
    ## 37   0  0.00 4.329e+05
    ## 38   0  0.00 3.275e+05
    ## 39   0  0.00 2.477e+05
    ## 40   0  0.00 1.874e+05
    ## 41   0  0.00 1.417e+05
    ## 42   0  0.00 1.072e+05
    ## 43   0  0.00 8.111e+04
    ## 44   0  0.00 6.136e+04
    ## 45   0  0.00 4.642e+04
    ## 46   0  0.00 3.511e+04
    ## 47   0  0.00 2.656e+04
    ## 48   0  0.00 2.009e+04
    ## 49   0  0.00 1.520e+04
    ## 50   0  0.00 1.150e+04
    ## 51   0  0.00 8.697e+03
    ## 52   0  0.00 6.579e+03
    ## 53   0  0.00 4.977e+03
    ## 54   0  0.00 3.765e+03
    ## 55   0  0.00 2.848e+03
    ## 56   0  0.00 2.154e+03
    ## 57   0  0.00 1.630e+03
    ## 58   0  0.00 1.233e+03
    ## 59   0  0.00 9.330e+02
    ## 60   0  0.00 7.060e+02
    ## 61   0  0.00 5.340e+02
    ## 62   0  0.00 4.040e+02
    ## 63   0  0.00 3.050e+02
    ## 64   0  0.00 2.310e+02
    ## 65   0  0.00 1.750e+02
    ## 66   0  0.00 1.320e+02
    ## 67   0  0.00 1.000e+02
    ## 68   0  0.00 7.600e+01
    ## 69   0  0.00 5.700e+01
    ## 70   0  0.00 4.300e+01
    ## 71   0  0.00 3.300e+01
    ## 72   0  0.00 2.500e+01
    ## 73   0  0.00 1.900e+01
    ## 74   1  3.28 1.400e+01
    ## 75   1  6.99 1.100e+01
    ## 76   1  9.12 8.000e+00
    ## 77   1 10.33 6.000e+00
    ## 78   1 11.03 5.000e+00
    ## 79   1 11.42 4.000e+00
    ## 80   1 11.65 3.000e+00
    ## 81   1 11.78 2.000e+00
    ## 82   1 11.86 2.000e+00
    ## 83   2 11.99 1.000e+00
    ## 84   3 17.49 1.000e+00
    ## 85   3 23.52 1.000e+00
    ## 86   3 26.98 0.000e+00
    ## 87   3 28.96 0.000e+00
    ## 88   3 30.10 0.000e+00
    ## 89   3 30.76 0.000e+00
    ## 90   3 31.14 0.000e+00
    ## 91   3 31.36 0.000e+00
    ## 92   4 31.99 0.000e+00
    ## 93   3 32.71 0.000e+00
    ## 94   3 32.78 0.000e+00
    ## 95   3 32.82 0.000e+00
    ## 96   4 33.15 0.000e+00
    ## 97   4 33.64 0.000e+00
    ## 98   4 33.93 0.000e+00
    ## 99   5 34.11 0.000e+00
    ## 100  5 34.52 0.000e+00

``` r
lasso1.cv<- cv.glmnet(mm1, mydata$y, alpha=1, lambda = s)
plot(lasso1.cv)
lasso1.cv$lambda.min
```

    ## [1] 0.01

``` r
lasso1.cv$lambda.1se
```

    ## [1] 0.4977024

``` r
abline(v=log(lasso1.cv$lambda.1se), lty=2, col=2)
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-18-1.png)<!-- -->

Ahora repetimos el mismo procedimiento para el modelo que incorpora la
función `ReLu`:

``` r
library(glmnet)
mm2<-model.matrix(y ~ -1+ReLu(x,c):poly(x, grado, raw=TRUE), data=mydata)
lasso2<- glmnet(mm2, mydata$y, alpha=1, lambda = s)  
print(lasso2)
```

    ## 
    ## Call:  glmnet(x = mm2, y = mydata$y, alpha = 1, lambda = s) 
    ## 
    ##     Df  %Dev    Lambda
    ## 1    0  0.00 1.000e+10
    ## 2    0  0.00 7.565e+09
    ## 3    0  0.00 5.722e+09
    ## 4    0  0.00 4.329e+09
    ## 5    0  0.00 3.275e+09
    ## 6    0  0.00 2.477e+09
    ## 7    0  0.00 1.874e+09
    ## 8    0  0.00 1.417e+09
    ## 9    0  0.00 1.072e+09
    ## 10   0  0.00 8.111e+08
    ## 11   0  0.00 6.136e+08
    ## 12   0  0.00 4.642e+08
    ## 13   0  0.00 3.511e+08
    ## 14   0  0.00 2.656e+08
    ## 15   0  0.00 2.009e+08
    ## 16   0  0.00 1.520e+08
    ## 17   0  0.00 1.150e+08
    ## 18   0  0.00 8.697e+07
    ## 19   0  0.00 6.579e+07
    ## 20   0  0.00 4.977e+07
    ## 21   0  0.00 3.765e+07
    ## 22   0  0.00 2.848e+07
    ## 23   0  0.00 2.154e+07
    ## 24   0  0.00 1.630e+07
    ## 25   0  0.00 1.233e+07
    ## 26   0  0.00 9.326e+06
    ## 27   0  0.00 7.055e+06
    ## 28   0  0.00 5.337e+06
    ## 29   0  0.00 4.037e+06
    ## 30   0  0.00 3.054e+06
    ## 31   0  0.00 2.310e+06
    ## 32   0  0.00 1.748e+06
    ## 33   0  0.00 1.322e+06
    ## 34   0  0.00 1.000e+06
    ## 35   0  0.00 7.565e+05
    ## 36   0  0.00 5.722e+05
    ## 37   0  0.00 4.329e+05
    ## 38   0  0.00 3.275e+05
    ## 39   0  0.00 2.477e+05
    ## 40   0  0.00 1.874e+05
    ## 41   0  0.00 1.417e+05
    ## 42   0  0.00 1.072e+05
    ## 43   0  0.00 8.111e+04
    ## 44   0  0.00 6.136e+04
    ## 45   0  0.00 4.642e+04
    ## 46   0  0.00 3.511e+04
    ## 47   0  0.00 2.656e+04
    ## 48   0  0.00 2.009e+04
    ## 49   0  0.00 1.520e+04
    ## 50   0  0.00 1.150e+04
    ## 51   0  0.00 8.697e+03
    ## 52   0  0.00 6.579e+03
    ## 53   0  0.00 4.977e+03
    ## 54   0  0.00 3.765e+03
    ## 55   0  0.00 2.848e+03
    ## 56   0  0.00 2.154e+03
    ## 57   0  0.00 1.630e+03
    ## 58   0  0.00 1.233e+03
    ## 59   0  0.00 9.330e+02
    ## 60   0  0.00 7.060e+02
    ## 61   0  0.00 5.340e+02
    ## 62   0  0.00 4.040e+02
    ## 63   0  0.00 3.050e+02
    ## 64   0  0.00 2.310e+02
    ## 65   0  0.00 1.750e+02
    ## 66   0  0.00 1.320e+02
    ## 67   0  0.00 1.000e+02
    ## 68   0  0.00 7.600e+01
    ## 69   0  0.00 5.700e+01
    ## 70   0  0.00 4.300e+01
    ## 71   0  0.00 3.300e+01
    ## 72   0  0.00 2.500e+01
    ## 73   0  0.00 1.900e+01
    ## 74   1  4.86 1.400e+01
    ## 75   1  8.57 1.100e+01
    ## 76   1 10.69 8.000e+00
    ## 77   1 11.90 6.000e+00
    ## 78   1 12.60 5.000e+00
    ## 79   1 12.99 4.000e+00
    ## 80   2 15.52 3.000e+00
    ## 81   2 18.28 2.000e+00
    ## 82   2 19.89 2.000e+00
    ## 83   2 20.79 1.000e+00
    ## 84   2 22.14 1.000e+00
    ## 85   2 22.58 1.000e+00
    ## 86   3 22.84 0.000e+00
    ## 87   2 24.18 0.000e+00
    ## 88   2 24.33 0.000e+00
    ## 89   3 25.44 0.000e+00
    ## 90   3 28.29 0.000e+00
    ## 91   3 29.94 0.000e+00
    ## 92   3 30.90 0.000e+00
    ## 93   3 31.46 0.000e+00
    ## 94   4 31.78 0.000e+00
    ## 95   4 31.97 0.000e+00
    ## 96   4 32.09 0.000e+00
    ## 97   4 32.16 0.000e+00
    ## 98   4 32.20 0.000e+00
    ## 99   4 32.23 0.000e+00
    ## 100  4 32.24 0.000e+00

``` r
lasso2.cv<- cv.glmnet(mm2, mydata$y, alpha=1, lambda = s)
plot(lasso2.cv)
lasso2.cv$lambda.min
```

    ## [1] 0.04037017

``` r
lasso2.cv$lambda.1se
```

    ## [1] 0.1629751

``` r
abline(v=log(lasso2.cv$lambda.1se), lty=2, col=2)
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-19-1.png)<!-- -->

Presentamos los ECM de ambos modelos y el gráfico que permita comparar
su grado de similitud.

``` r
## Gráficos de los modelos
p1.1se<-predict(lasso1, s = lasso1.cv$lambda.1se, newx = mm1)
p1.min<-predict(lasso1, s = lasso1.cv$lambda.min, newx = mm1)
p2.1se<-predict(lasso2, s = lasso2.cv$lambda.1se, newx = mm2)
p2.min<-predict(lasso2, s = lasso2.cv$lambda.min, newx = mm2)

plot(mydata$x,mydata$y,main="Comparación del grado de similitud de los dos modelos")
lines(mydata$x, p1.1se, col='green')
lines(mydata$x, p1.min, col='blue')
lines(mydata$x, p2.1se, col='red')
lines(mydata$x, p2.min, col='orange')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-20-1.png)<!-- -->

``` r
## ECM de los modelos

# 1 1se
cuadr1 <- (mydata$y-p1.1se)^2
ecm1 <- (sum(cuadr1))/length(mydata$y)
print(c("ECM por poly, 1se:", round(ecm1,2)))
```

    ## [1] "ECM por poly, 1se:" "1692.29"

``` r
# 1 min
cuadr1 <- (mydata$y-p1.min)^2
ecm1 <- (sum(cuadr1))/length(mydata$y)
print(c("ECM por poly, min:", round(ecm1,2)))
```

    ## [1] "ECM por poly, min:" "1517.52"

``` r
#2 1se
cuadr2 <- (mydata$y-p2.1se)^2
ecm2 <- (sum(cuadr2))/length(mydata$y)
print(c("ECM por ReLu*poly, 1se:", round(ecm2,2)))
```

    ## [1] "ECM por ReLu*poly, 1se:" "1661.77"

``` r
#2 min
cuadr2 <- (mydata$y-p2.min)^2
ecm2 <- (sum(cuadr2))/length(mydata$y)
print(c("ECM por ReLu*poly, min:", round(ecm2,2)))
```

    ## [1] "ECM por ReLu*poly, min:" "1576.55"

## Predicción extra-muestral

Hemos ajustado varios modelos, en los que hemos calculado el ECM dentro
del rango de valores observados, y en esta última parte vamos a comparar
los modelos por su comportamiento fuera del rango de valores observados
(para instantes mayores a los observados). Empezamos por definir una
secuencia de nuevos datos mayores que el máximo de `times` y predecimos
con cada uno de los modelos. Por ejemplo, podemos estimar la aceleración
hasta el instante $times=70$ en $30$ valores intermedios entre el máximo
de la muestra y $70$.

``` r
a<-max(mydata$x)
a
```

    ## [1] 57.6

``` r
b<-70
nuevax<-c(mydata$x,seq(a,b,length=30))
```

Comparamos gráficamente los modelos parametricos. Solo un modelo captura
mejor que al aumentar el tiempo la aceleración debería tender de nuevo a
$0$: ‘poly(x, gr.cv)’, donde $gr.cv=19$. En cuanto a los Mínimos
Cuadrados Regularizados, el modelo lasso1 va hacia abajo, mientras el
modelo lasso2 va hacia arriba.

``` r
# DATOS
plot(mydata$x,mydata$y,main="Modelo predictivo fuera del soporte", xlim=c(0,max(nuevax)))

# CV
lines(nuevax, predict(glm( y ~ poly(x, gr.cv),data = mydata),
                      newdata=data.frame(x=nuevax)), col='green')

# AIC
lines(nuevax, predict(glm( y ~ poly(x, gr.aic),data = mydata),
                      newdata=data.frame(x=nuevax)), col='blue')

# RELU Y POLY
lines(nuevax, predict(glm( y ~ -1+ReLu(x,c.mejor)*poly(x,grado),data = mydata),
                      newdata=data.frame(x=nuevax)), col='red')

#VOLUNTARIA
lines(nuevax, predict(glm( y ~ -1+ReLu(x,c)*poly(x,m),data = mydata),
                      newdata=data.frame(x=nuevax)), col='orange')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-22-1.png)<!-- -->

``` r
## LASSO 1
p1.1se<-predict(lasso1, s = lasso1.cv$lambda.1se, newx = mm1)
p1.min<-predict(lasso1, s = lasso1.cv$lambda.min, newx = mm1)
plot(mydata$x,mydata$y,main="Comparación del grado de similitud de los dos modelos")
lines(mydata$x, p1.1se, col='green')
lines(mydata$x, p1.min, col='blue')

# LASSO 2
p2.1se<-predict(lasso2, s = lasso2.cv$lambda.1se, newx = mm2)
p2.min<-predict(lasso2, s = lasso2.cv$lambda.min, newx = mm2)
lines(mydata$x, p2.1se, col='red')
lines(mydata$x, p2.min, col='orange')
```

![](Prediction_Models_files/figure-gfm/unnamed-chunk-22-2.png)<!-- -->
