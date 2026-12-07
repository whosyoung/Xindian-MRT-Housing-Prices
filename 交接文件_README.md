最终留下的模型是：log(price) ~ log(distance) + age + age² + date + stores + latitude + longitude，没有交互项。

每个变量是这样定下来的：

distance 是我们研究问题的核心，所以一定保留。价格在离 MRT 第一公里内掉得很快，之后就变平了，取 log 之后更接近直线，拟合也明显变好，所以用 log(distance)。

age 和价格不是直线关系，房龄越大价格先下降，大概 25 到 30 年之后就不怎么降了，所以加了 age²，检验也显著。

date、latitude、longitude 删掉任何一个模型都会明显变差，所以都留着。

stores 删掉的话影响不大，但它本身是显著的，而且研究问题里说了要控制便利店数量，所以也留下了。

price 取 log 是因为不取的话残差会越来越散，取 log 之后就正常了，而且系数也更好解释。

交互项试了 6 个，都不显著，所以没加。

结果是 log(distance) 的系数是 -0.144，意思是离 MRT 远 10%，单价大概低 1.4%。

详细的过程在 Appendix_Model_Selection.md 里
