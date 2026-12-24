-- For every post: works out the reading time shown in the header,
-- and adds the "Share this post" row at the end.

function Pandoc(doc)
  if not quarto.doc.is_format("html") or doc.meta.date == nil then return doc end

  local count = 0
  pandoc.walk_block(pandoc.Div(doc.blocks), { Str = function() count = count + 1 end })
  doc.meta["read-minutes"] = tostring(math.max(1, math.floor(count / 275)))

  local title = pandoc.utils.stringify(doc.meta.title or ""):gsub("&", "&amp;"):gsub('"', "&quot;")
  doc.blocks:insert(pandoc.RawBlock("html", ([[
<div class="j-share" data-title="%s">
  <strong>Share this post</strong>
  <div><a class="j-arrow" data-share="linkedin" href="#" target="_blank" rel="noopener">LinkedIn</a>
  <a class="j-arrow" data-share="facebook" href="#" target="_blank" rel="noopener">Facebook</a>
  <a class="j-arrow" data-share="x" href="#" target="_blank" rel="noopener">X</a>
  <a class="j-arrow" data-share="email" href="#">Email</a>
  <button class="j-arrow" type="button">Copy</button></div>
</div>]]):format(title)))
  return doc
end
