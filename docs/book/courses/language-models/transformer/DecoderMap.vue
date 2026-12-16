<template>
  <figure class="lm-fig decoder-map">
    <div class="caption">两层因果解码器</div>
    <div class="strip" aria-label="八个输入位置，最后一行是问甲">
      <span v-for="(w,i) in ['甲红','乙蓝','丙绿','·','·','·','·','问甲']" :key="i">{{ w }}</span>
    </div>
    <div class="down">↓</div>
    <div>按 token 编号查嵌入表</div>
    <div class="down">↓</div>
    <div class="block">
      <div class="repeat">连续两层 · 每层有自己的参数</div>
      <div class="step mix">
        <strong>从前文和自己读取</strong>
        <div>归一化 → 多头自注意力 → 加回原行</div>
        <div class="where">RoPE 作用在查询和键上</div>
      </div>
      <div class="down">↓</div>
      <div class="step">
        <strong>在每一行内组合信息</strong>
        <div>归一化 → 前馈网络 → 加回原行</div>
      </div>
    </div>
    <div class="down">↓</div>
    <div>提问行 → 末端归一化 → 词表投影</div>
    <div class="down">↓</div>
    <strong>预测答案的词表分数</strong>
    <figcaption>每个位置都有自己的表示。两层都处理全部八行，图的末端只跟踪「问甲」这一行的预测。</figcaption>
  </figure>
</template>

<style src="./figures.css"></style>
<style scoped>
.decoder-map{text-align:center;font-size:14px}
.caption{font-size:16px;font-weight:650;margin-bottom:12px}
.strip{display:grid;grid-template-columns:repeat(8,1fr);gap:3px;max-width:424px;margin:auto}
.strip span{border-radius:5px;border:1px solid var(--edge);background:var(--panel);padding-block:4px;font-size:13px}
.strip span:last-child,.step.mix{border-color:var(--teal);background:var(--faint)}
.strip span:last-child,.mix strong{color:var(--teal)}
.down{color:var(--quiet);line-height:1.4}
.block{max-width:425px;margin:auto;border:1px dashed var(--blue);padding:6px 10px 10px;border-radius:12px}
.repeat{font-size:13px;color:var(--blue);margin-bottom:5px}
.where{font-size:13px;color:var(--quiet)}
.step{border:1px solid var(--edge);border-radius:8px;background:var(--panel);padding:7px 2px}
.step strong{display:block;margin-bottom:2px}
@media(max-width:400px){.decoder-map{font-size:13px}.strip{gap:2px}.strip span{font-size:12px}.block{padding:5px}}
</style>
