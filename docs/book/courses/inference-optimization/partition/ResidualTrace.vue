<script setup>
import { ref, computed } from 'vue'
import '../capture/panels.css'
import cuts from '../../../../../examples/inference-optimization/results/partition/cuts.json'

const stages = [
  { name:'Python', value:'r = x.float() + skip.float()', left:'r.square().mean(…)', right:'r * inv',
    clue:'局部名字 r 同时出现在求均方和乘缩放因子的表达式里。', source:'cuts.py · residual' },
  { name:'Dynamo FX', value:'r = float_1 + float_2', left:'square = r.square()', right:'mul = r * inv',
    clue:'两个使用者引用同一个加法节点。此时还没有指定如何存储 r。', source:'cuts.json · whole.input' },
  { name:'AOT 后的 FX', via:'逆均方根 rsqrt', value:'add = aten.add.Tensor(…)', left:'pow_1 = …(add, 2)', right:'mul = …(add, rsqrt)',
    clue:'沿两条输入边回查，仍然都指向 add。另一个名为 add_1 的节点加的是稳定项。', source:'cuts.json · whole.parts[0].lowered' },
  { name:'融合前', left:'op0 · 归约', right:'op1 · 逐点', a:'ops.add → 平方', b:'ops.add → 乘逆均方根', via:'buf0 · 32 个平方和',
    clue:'两个循环各自读取 x、skip 并相加。只有每行一个的平方和需要从左边交给右边。', source:'ir.txt · 第 29、67 行' },
  { name:'融合后', left:'op0 · 归约', right:'op1 · 逐点', a:'ops.add → 平方', b:'ops.add → 乘逆均方根', via:'内部依赖 buf0', group:'op0_op1 · 一个调度组',
    clue:'两个循环进入同一调度组，仍要等行内平方和算好才能输出。是否需要为它分配全局存储，还要继续往下看。', source:'ir.txt · 第 84 行起' },
  { name:'Triton', left:'第一次遍历', right:'第二次遍历', a:'tmp4 = tmp1 + tmp3', b:'tmp13 = tmp10 + tmp12', via:'tmp7 · tl.sum 的结果', group:'同一内核 · 归约前后',
    clue:'两次相加分处 tl.sum 两侧。归约结果在内核内传递，包装函数只为最终输出分配空间。', source:'loops.txt · 原程序 105、110、122 行' },
  { name:'GPU 代码', left:'TTGIR · 40 行', right:'TTGIR · 57 行', a:'%tmp4 = arith.addf …', b:'%tmp13 = arith.addf …', via:'行内归约',
    group:'设备记录 · '+cuts.data.whole.kernels.length+' 次内核启动',
    clue:'两次相加的输入来自两轮加载。PTX 中两次都读 %rd2 和 %rd5 指向的地址。这里看不出实际访问显存的次数。', source:'layout.txt · TTGIR 和 PTX 节选，cuts.json · whole.kernels' }
]
const index = ref(1)
const current = computed(()=>stages[index.value])
</script>

<template>
<figure class="runfig trace">
  <div class="frame">
    <div class="heading">同一个残差值，两个使用者</div>
    <div class="controls">
      <button type="button" v-for="(stage,n) in stages" :key="stage.name"
              :aria-pressed="index===n" @click="index=n">{{ stage.name }}</button>
    </div>
    <div class="canvas">
      <div v-if="current.value" class="origin codeval">{{ current.value }}</div>
      <div v-else class="reads"><span>读 x、skip</span><span>读 x、skip</span></div>
      <div :class="current.value ? 'branch' : 'parallel'" aria-hidden="true"></div>
      <section :class="{fused:current.group}">
        <strong v-if="current.group">{{current.group}}</strong>
        <div class="paths">
          <div><b>① 算行统计量</b><span>{{current.left}}</span><span class="codeval">{{current.a}}</span></div>
          <div><b>② 算输出元素</b><span>{{current.right}}</span><span class="codeval">{{current.b}}</span></div>
        </div>
        <div class="via">① → {{ current.via || '逆均方根 inv' }} → ②</div>
      </section>
    </div>
    <div class="result" aria-live="polite">{{current.clue}}</div>
    <div class="note">{{current.source}}</div>
  </div>
  <figcaption>只追踪整图版的残差。上方标出相加所需的输入或两个使用者共享的值，下方的箭头表示行统计量带来的依赖。切换“融合前”和“融合后”，观察哪一层边界发生了变化。代码按原记录简写。</figcaption>
</figure>
</template>
<style scoped>
.trace .canvas{text-align:center}
.origin,.reads span{display:inline-block;background:var(--sel);color:var(--tone);border-radius:6px;padding:5px}
.reads,.paths{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.branch,.parallel{width:50%;height:15px;margin:0 auto;border-inline:2px solid var(--tone)}
.branch{position:relative;margin-top:12px;border-top:2px solid var(--tone)}
.branch::before{content:"";position:absolute;bottom:100%;height:12px;left:50%;border-left:2px solid var(--tone)}
.fused{border:2px solid var(--tone);border-radius:10px;padding:5px}
.fused strong{color:var(--tone);display:block;padding-bottom:4px}
.paths>div{display:grid;align-content:start;gap:5px;border:1px solid var(--rule);background:var(--vp-c-bg);padding:9px 3px;border-radius:6px}
.via{padding:7px 0 2px}
@media(max-width:460px){.trace .canvas{font-size:12px}.trace .paths{gap:4px}}
</style>
