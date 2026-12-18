# Certify a Jenga reset

For each scene in `/app/scenes.json`, decide whether the robot can certify that
the requested tower is complete. Every layer from 1 through `layers` needs three
horizontal blocks, one in each slot −1, 0 and 1. Each pair in `empty` is a
[layer, slot] confirmed empty. Each pair in `hidden` is unobserved, with no
previous confirmation. All other slots contain correctly aligned blocks.

Return `built` only when every required slot is confirmed occupied. Otherwise
return `incomplete`. Write a single JSON object to `/app/answers.json` mapping
every scene ID to its decision. Include no other keys. The primary reward
requires every decision to be correct. Accuracy is also reported.

This is a decision using synthetic geometric observations. No motion or
perception service is needed.
