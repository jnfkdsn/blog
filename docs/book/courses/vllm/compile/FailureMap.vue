<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(2)
const records=[
 ['跟踪','要求完整图却遇到 graph_break','Unsupported','重新划定可编译入口，或把这段行为表达为编译器能处理的操作。'],
 ['装载','内联文件内容变化','校验异常','通常可以重建。强制要求装载时向上抛出。'],
 ['服务','33 行，最大的提示图只有 32 行','NONE · 0 次重放','调用已有程序。下一步的一行解码仍重放一次。'],
 ['工作区变化','扩容使捕获时的地址失效','需要重新捕获','在安全时机丢弃旧图，准备新空间后重新捕获。'],
 ['启动','Inductor 配置项不存在','AttributeError','本次没有开始服务。修正配置后新建引擎。']]
const row=computed(()=>records[i.value])
</script>

<template>
<figure class="ve vc" data-demo="FailureMap">
<div class="controls"><button v-for="(s,j) in ['跟踪中断','来源过期','没有规格','工作区换址','编译失败']" :key="s" @click="i=j" :aria-pressed="i===j">{{s}}</button></div>
<div class="flow" aria-live="polite"><div class="box">{{row[0]}}　{{row[1]}}<span class="metric">{{row[2]}}</span></div>
 <div class="lane" :class="i===2?'safe':'warn'">{{row[3]}}</div></div>
<figcaption>缺规格和错误配置来自整模实验，跟踪与来源校验来自局部实验，工作区变化依据弹性专家并行的源码。</figcaption>
</figure>
</template>
