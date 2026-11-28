import torch

class OZ_Trainer:
    def __init__(self, model, config, t_config, device):
        self.model = model
        self.cfg = config
        self.t_cfg = t_config
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=t_config['learning_rate'], 
            weight_decay=t_config['weight_decay']
        )

    def train_step(self, x, y, accumulation_step):
        x, y = x.to(self.device), y.to(self.device)
        
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            _, loss = self.model(x, y)
        
        loss = loss / self.t_cfg['accumulation_steps']
        loss.backward()
        
        if accumulation_step % self.t_cfg['accumulation_steps'] == 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            
        return loss.item() * self.t_cfg['accumulation_steps']