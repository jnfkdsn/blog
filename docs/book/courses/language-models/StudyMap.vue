<script setup>
import { ref, computed } from 'vue'

// Each stop links to the first lesson in that part of the route.
const routes = [
  ['语言模型基础', '1–18',
    '用自己的语料训练一个解码器，再把检查点交给另一份实现。',
    [['1–4', '概率与词表', 'text/probability'], ['5–10', '注意力与解码器', 'transformer/paths'], ['11–15', '训练与生成', 'generation/training'], ['16–18', '真实权重', 'checkpoint/groups']],
    ['独立实践', 'checkpoint/project']],
  ['推理系统', '1–9、13–14、16–18',
    '哪些行决定下一次采样，哪些计算在新请求到来后还能复用？',
    [['1–9', '因果解码器', 'text/probability'], ['13–14', '采样与缓存', 'generation/sampling'], ['16–18', 'KV 头与检查点', 'checkpoint/groups']],
    ['大模型推理原理', '../inference-systems/']],
  ['长上下文', '5–9、14、16、19–23、41–42',
    '逐位置保留、选择和压缩历史，分别改变了哪些读取？',
    [['5–9', '多头注意力', 'transformer/paths'], ['14', '增量计算', 'generation/cache'], ['16', 'KV 分组', 'checkpoint/groups'], ['19–23', '窗口与压缩', 'history/extension'], ['41–42', '全局 KV', 'deepseek/ced']],
    ['可见范围与预测损失', 'history/information']],
  ['线性注意力与状态空间', '5–9、14–15、24–29',
    '不断追加的历史能否改写成固定大小的状态？哪些记录还找得回来？',
    [['5–9', '查询与读出', 'transformer/paths'], ['14–15', '分块与梯度', 'generation/cache'], ['24–28', '递推与并行', 'recurrence/kernel'], ['29', '混合注意力', 'recurrence/hybrid']],
    ['四种历史表示的比较', 'recurrence/records']],
  ['MoE 与条件计算', '8、16–18、30–33',
    '一次预测会用到哪些参数？换一条请求，哪些数据也要跟着换？',
    [['8', '前馈层', 'transformer/residual'], ['16–18', '结构与权重', 'checkpoint/groups'], ['30–31', '路由与专家', 'experts/router'], ['32–33', '查表与混合架构', 'experts/address']],
    ['路由器怎样学习', 'experts/learning']],
  ['网络深度与残差', '8–9、34–35、41',
    '同一个位置在许多层留下的表示，怎样参与后面的计算？',
    [['8–9', '普通残差', 'transformer/residual'], ['34', '多路残差', 'depth/streams'], ['35', '层间读取', 'depth/attnres'], ['41', '跨层传递', 'deepseek/ced']],
    ['历史状态、参数与层间表示', 'depth/state']],
  ['预测目标', '1–4、10–14、36–37',
    '两章可以分开读。多词元预测用到第 3、13、14 章，离散扩散可从第 3、10、14 章进入。',
    [['1–4', '条件概率', 'text/probability'], ['10–14', '可见性与生成', 'transformer/encoder'], ['36', '多词元预测', 'prediction/targets'], ['37', '离散扩散', 'prediction/objective']],
    ['从预测到接受候选', 'prediction/draft']],
  ['多模态模型', '3、7–10、38–40',
    '图像、音频和文字怎样进入同一段交互？生成语音时又要遵守什么时间关系？',
    [['3', '监督位置', 'text/teacher-forcing'], ['7–10', '坐标与融合', 'transformer/position'], ['38', '视觉语言', 'multimodal/coordinates'], ['39–40', '语音与全模态', 'multimodal/audio']],
    ['交互与打断', 'multimodal/duplex']],
  ['完整混合架构', '23、32、34、41–42',
    '同一套模型把历史、短语和多路残差分别放在哪里？一次分叉要保留什么？',
    [['23', '跨层共享', 'history/sharing'], ['32', '短语记忆', 'experts/address'], ['34', '多路残差', 'depth/streams'], ['41–42', '生成与恢复', 'deepseek/ced']],
    ['完整状态与分支快照', 'deepseek/restore']],
  ['架构与研究方法', '11–12、19、43–45',
    '同一份训练记录能支持哪些结论？先对一份隐去名字的模型作出预测，再打开参考实现。',
    [['11–12', '训练与计分', 'generation/training'], ['19', '感受野', 'history/extension'], ['43–44', '预算与消融', 'research/cost'], ['45', '陌生配置', 'research/case']],
    ['三条异常记录的联合干预', 'research/heads#三条例外']]
]
const active = ref(0)
const route = computed(() => routes[active.value])
function link(path) {
  const [slug, id] = path.split('#')
  if (slug.endsWith('/')) return slug
  return './' + slug + '.html' + (id ? '#' + id : '')
}
</script>

<template>
  <section class="study" aria-label="按方向选择阅读路线">
    <div class="choices">
      <button v-for="([name], i) in routes" :key="name" type="button"
              :aria-pressed="i === active" @click="active = i">{{ name }}</button>
    </div>
    <div class="path" aria-live="polite">
      <div class="label">第 {{ route[1] }} 章</div>
      <div class="line">{{ route[2] }}</div>
      <div class="stops">
        <a v-for="[n, name, path] in route[3]" :key="path" :href="link(path)">
          <span>{{ n }}</span>{{ name }}
        </a>
      </div>
      <div class="more">延伸阅读　<a :href="link(route[4][1])">{{ route[4][0] }}</a></div>
    </div>
  </section>
</template>

<style scoped>
.study { border:1px solid var(--vp-c-divider); border-radius:14px; overflow:hidden; margin:1rem 0; font-size:14px; line-height:1.55; }
.choices { display:flex; flex-wrap:wrap; gap:5px; padding:12px; background:var(--vp-c-bg-soft); }
.choices button { padding:5px 9px; font:inherit; color:var(--vp-c-text-2); border-radius:7px; border:1px solid transparent; }
.choices button:hover { color:var(--vp-c-brand-1); background:var(--vp-c-bg); }
.choices button[aria-pressed=true] { color:var(--vp-c-brand-1); background:var(--vp-c-bg); border-color:var(--vp-c-brand-1); font-weight:600; }
.study :focus-visible { outline:2px solid var(--vp-c-brand-1); outline-offset:1px; }
.path { padding:16px 18px; }
.label { font-weight:650; color:var(--vp-c-brand-1); font-variant-numeric:tabular-nums; }
.line { margin-top:5px; font-size:15px; }
.stops { display:flex; gap:18px; margin:16px 0; }
.stops a { display:flex; position:relative; flex-direction:column; flex:1; align-items:center; justify-content:center; gap:5px; text-align:center; text-decoration:none; color:var(--vp-c-text-1); font-size:13px; line-height:1.4; padding:9px 3px; background:var(--vp-c-bg-soft); border-radius:8px; }
.stops span { color:var(--vp-c-brand-1); font-size:14px; font-weight:650; }
.stops a+a::before { position:absolute; left:-18px; top:50%; transform:translateY(-50%); width:18px; content:'→'; color:var(--vp-c-text-2); }
.stops a:hover { background:var(--vp-c-brand-soft); color:var(--vp-c-brand-1); }
.more { border-top:1px solid var(--vp-c-divider); padding-top:11px; color:var(--vp-c-text-2); }
@media (max-width:620px) {
  .choices { gap:4px; padding:9px; }
  .choices button { font-size:13px; padding:4px 6px; }
  .path { padding:13px; }
  .stops { flex-direction:column; gap:13px; }
  .stops a { flex-direction:row; justify-content:flex-start; padding:7px; font-size:14px; }
  .stops span { width:66px; }
  .stops a+a::before { content:'↓'; left:31px; top:-7px; font-size:12px; }
}
</style>
