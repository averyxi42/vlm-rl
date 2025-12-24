def make_env():
    # --- Standard Habitat Imports ---
    from habitat.config.default import get_config
    from habitat import make_dataset
    from habitat.config import read_write
    from habitat.config.default_structured_configs import (
        TopDownMapMeasurementConfig,
        FogOfWarConfig,
    )
    from habitat.gym import make_gym_from_config
    from habitat.core.dataset import EpisodeIterator  
    # --- Compatibility Imports ---
    from shimmy.openai_gym_compatibility import GymV21CompatibilityV0
    from envs.egocentric_nav import HabitatRenderWrapperFancy, StopPenaltyWrapper
    import numpy as np
    
    # --- THIS IS THE FIX ---
    # Import both libraries with distinct names
    import gym as old_gym  # The library Habitat-gym uses
    # import gymnasium       # The library SB3/Shimmy uses (no 'as gym')
    # -------------------------

    # --- Your Config Logic ---
    config_env = get_config("configs/""objectnav_hm3d_rgbd_semantic.yaml")
    with read_write(config_env):
        config_env.habitat.dataset.split = "val"
        config_env.habitat.task.measurements.top_down_map = (
            TopDownMapMeasurementConfig(
                map_padding=3,
                map_resolution=512,
                draw_goal_positions=True,
                draw_shortest_path=True,
                draw_view_points=True,
                draw_border=True,
                fog_of_war=FogOfWarConfig(draw=True, visibility_dist=5, fov=72),
            )
        )
    dataset = make_dataset(
        config_env.habitat.dataset.type, config=config_env.habitat.dataset
    )
    
    # 1. Create the old env
    env = make_gym_from_config(config_env, dataset)
    env.unwrapped.unwrapped.habitat_env.episode_iterator = EpisodeIterator(
        dataset.episodes,
        cycle=True,
        shuffle=True,          # Randomizes scene order on every cycle
        group_by_scene=False,   # Keeps episodes of same scene contiguous
        seed=17                # Deterministic seed for reproducibility
    )
    # 2. Apply the patch
    for key, space in env.observation_space.spaces.items():
        
        # --- THIS IS THE FIX ---
        # Check using the OLD gym library
        if isinstance(space, old_gym.spaces.Box):
        # -------------------------
        
            if (space.low > space.high).any():
                print(f"   WARNING: Fixing invalid observation space for '{key}'.")
                print(f"     Old space: low={space.low.min()}, high={space.high.max()}")

                new_high = np.maximum(space.low, space.high)

                # --- THIS IS THE FIX ---
                # Create a new space using the OLD gym library
                new_space = old_gym.spaces.Box(
                    low=space.low,
                    high=new_high,
                    shape=space.shape,
                    dtype=space.dtype,
                )
                # -------------------------

                env.observation_space.spaces[key] = new_space
                print(f"     New space: low={new_space.low.min()}, high={new_space.high.max()}")
    shimmy_env = GymV21CompatibilityV0(env=env)
    
    # 4. (NEW) Apply the render wrapper
    final_env = HabitatRenderWrapperFancy(shimmy_env)
    final_env = StopPenaltyWrapper(final_env,0.6)
    return final_env

import base64
import io
import re
from PIL import Image
def make_detailed_episode_html(
    agent, 
    obs_history: list, 
    info_history: list, 
    current_episode, 
):
    """
    Generates a comprehensive HTML report for a navigation episode.
    
    Args:
        agent: The OpenAINavAgent instance.
        obs_history: List of observations (from the loop).
        info_history: List of info dicts (from the loop).
        current_episode: The episode object from env.unwrapped.current_episode()
        filename: Output filename.
    """
    
    # --- 1. Extract Metadata ---
    # Extract Goal Name from the first observation
    if obs_history:
        first_obs = obs_history[0]
        goal_id = first_obs['objectgoal'][0]
        if hasattr(goal_id, 'item'): 
            goal_id = goal_id.item()
        target_name = agent.id_to_name_mapping.get(goal_id, "Unknown Object")
    else:
        target_name = "Unknown"

    # Extract Episode ID
    # Handle different gym/habitat wrapper types for current_episode
    ep_id = getattr(current_episode, 'episode_id', 'Unknown ID')
    scene_id = getattr(current_episode, 'scene_id', 'Unknown Scene')
    model = agent.model_name
    # Determine Final Status
    final_success = False
    if info_history and 'success' in info_history[-1]:
        final_success = bool(info_history[-1]['success'])
    
    status_color = "#28a745" if final_success else "#d9534f"
    status_text = "SUCCESS" if final_success else "FAILURE"

    # --- 2. CSS Styles ---
    css = """
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #f4f4f9; padding: 20px; color: #333; }
        .container { max-width: 1100px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 4px 10px rgba(0,0,0,0.1); }
        
        /* Header */
        .header { border-bottom: 2px solid #eee; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: center; }
        .header h1 { margin: 0; font-size: 24px; color: #2c3e50; }
        .meta-tag { background: #eee; padding: 5px 10px; border-radius: 4px; font-size: 0.9em; margin-right: 10px; }
        .status-badge { color: white; padding: 8px 15px; border-radius: 4px; font-weight: bold; letter-spacing: 1px; }
        
        /* Step Layout */
        .step-row { display: flex; border: 1px solid #e0e0e0; border-radius: 6px; margin-bottom: 20px; overflow: hidden; }
        
        /* Column 1: Image */
        .col-img { flex: 0 0 320px; background: #f9f9f9; padding: 10px; display: flex; align-items: center; justify-content: center; border-right: 1px solid #eee; }
        .col-img img { max-width: 100%; border-radius: 4px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        
        /* Column 2: Agent Brain */
        .col-brain { flex: 1; padding: 20px; border-right: 1px solid #eee; }
        .step-title { font-weight: bold; color: #7f8c8d; font-size: 0.85em; text-transform: uppercase; margin-bottom: 10px; }
        .reasoning-text { line-height: 1.5; font-size: 0.95em; }
        .action-highlight { color: #d9534f; background-color: #fdf2f2; padding: 2px 6px; border-radius: 3px; font-weight: bold; }
        
        /* Column 3: Metrics */
        .col-metrics { flex: 0 0 220px; padding: 20px; background: #fafafa; font-size: 0.85em; }
        .metric-item { display: flex; justify-content: space-between; margin-bottom: 8px; border-bottom: 1px dashed #ddd; padding-bottom: 2px; }
        .metric-key { color: #666; }
        .metric-val { font-weight: bold; font-family: monospace; }
        
        /* Utility */
        b { color: #333; }
    </style>
    """

    # --- 3. Build HTML Body ---
    html = f"""
    <html>
    <head><title>Episode {ep_id} Report</title>{css}</head>
    <body>
        <div class="container">
            <div class="header">
                <div>
                    <h1>Navigation Report: {model}</h1>
                    <div style="margin-top:10px;">
                        <span class="meta-tag">Episode: <b>{ep_id}</b></span>
                        <span class="meta-tag">Scene: <b>{scene_id}</b></span>
                        <span class="meta-tag">Target: <b style="color:#007bff">{target_name}</b></span>
                        <span class="meta-tag">Prompt mode: <b style="color:#007bff">{agent.mode}</b></span>
                    </div>
                </div>
                <div class="status-badge" style="background-color: {status_color};">
                    {status_text}
                </div>
            </div>
    """
    
    # Iterate through agent history
    # We use agent.reasoning_history as the anchor.
    # Note: info_history[i] is state BEFORE step i. info_history[i+1] is state AFTER step i.
    # We usually want to show the metrics AFTER the action was taken (the result).
    
    steps = len(agent.reasoning_history)
    
    for i in range(steps):
        # A. Prepare Image
        if i < len(agent.rgb_history):
            rgb_array = agent.rgb_history[i]
            img = Image.fromarray(rgb_array)
            buffered = io.BytesIO()
            img.save(buffered, format="JPEG", quality=80)
            img_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        else:
            img_b64 = "" # Should not happen if logic is correct

        # B. Prepare Reasoning
        raw_reasoning = agent.reasoning_history[i]
        if raw_reasoning is None:
            raw_reasoning = ""
        # Basic markdown-ish parsing
        reasoning_html = raw_reasoning.replace('\n', '<br>')
        reasoning_html = re.sub(r'\*\*(.*?)\*\*', r'<span class="action-highlight">\1</span>', reasoning_html)

        # C. Prepare Metrics
        # We try to grab info_history[i+1] (Result of action). 
        # If we are at the very last step and env didn't step again, fallback to last available.
        info_idx = i + 1
        if info_idx >= len(info_history):
            info_idx = len(info_history) - 1
            
        current_info = info_history[info_idx] if info_history else {}
        
        metrics_html = ""
        ignored_keys = ['top_down_map', 'fog_of_war_mask', 'agent_map_coord', 'agent_angle', 'map']
        
        for k, v in current_info.items():
            if k in ignored_keys:
                continue
            
            # Format numbers nicely
            val_str = str(v)
            if isinstance(v, float):
                val_str = f"{v:.4f}"
            
            metrics_html += f"""
            <div class="metric-item">
                <span class="metric-key">{k.replace('_', ' ').title()}</span>
                <span class="metric-val">{val_str}</span>
            </div>
            """

        # D. Assemble Row
        html += f"""
        <div class="step-row">
            <div class="col-img">
                <img src="data:image/jpeg;base64,{img_b64}" />
            </div>
            <div class="col-brain">
                <div class="step-title">Step {i+1}</div>
                <div class="reasoning-text">{reasoning_html}</div>
            </div>
            <div class="col-metrics">
                <div class="step-title">Metrics (Post-Action)</div>
                {metrics_html}
            </div>
        </div>
        """

    html += """
        </div>
    </body>
    </html>
    """
    return html
    

import base64
import io
import numpy as np
from PIL import Image
from openai import OpenAI
import re
import imageio.v3 as iio  # Required for stitching frames into MP4

class OpenAINavAgent:
    def __init__(
        self, 
        model_name: str = 'Qwen/Qwen3-VL-8B-Instruct', 
        api_base_url: str = "http://localhost:8172/v1",
        api_key: str = "",
        max_history: int = 20,  # Video models can handle more frames efficiently,
        mode='convo'
    ):
        self.client = OpenAI(base_url=api_base_url, api_key=api_key)
        self.model_name = model_name
        self.max_history = max_history
        self.mode = mode
        # 1. Define Category Mapping
        self.category_mapping = {
            'chair': 0, 'bed': 1, 'plant': 2, 'toilet': 3, 'tv_monitor': 4, 'sofa': 5
        }
        self.id_to_name_mapping = {v: k for k, v in self.category_mapping.items()}
        
        # Action Space
        self.action_map = {
            "STOP": 0, "MOVE_FORWARD": 1, "TURN_LEFT": 2, "TURN_RIGHT": 3, "LOOK_UP": 4, "LOOK_DOWN": 5
        }
        
        # Buffer stores raw numpy arrays now, to avoid repeated encoding/decoding when building video
        
        # self._init_system_prompt()
        self.reset()
    def build_system_prompt(self,goal):
        valid_actions = ", ".join(self.action_map.keys())
        import textwrap

        system_prompt = textwrap.dedent(f"""\
        You are a visual navigation agent tasked with finding "{goal}" in an unknown environment.
        You will receive a sequence of observations showing your movement history up to the current moment.

        **Action Space:**
        [STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, LOOK_UP, LOOK_DOWN]

        **Your Mission:**
        1. Analyze the observation history to understand your current location and orientation.
        2. Select the next discrete action to navigate efficiently towards the goal.

        **Critical Constraints:**
        * **Collision Detection:** If your previous action was MOVE_FORWARD but the visual observation did not change significantly, you have collided. You MUST turn or move away immediately. Do not keep pushing forward.
        * **Success Condition:** Output **STOP** ONLY when the target is plainly in view, centered, and within 1 meter (close enough to touch).

        **Output Format:**
        Respond with the selected action inside double asterisks.
        """)

        return system_prompt

        # return (
        #     "[Instructions]:\n"
        #     f"You are a visual navigation agent. \n"
        #     f"The available discrete actions are: [{valid_actions}]. "
        #     "Analyze the historical sequence which shows your movement history up to the current moment. \n"
        #     "Briefly reason about the spatial layout and the direction to the target.\n"
        #     "Finally, output the selected action inside double asterisks, like **MOVE_FORWARD**. \n"
        #     "Explore efficiently. ONLY when when the target is plainly in view, and within 1 meter away, output **STOP**.\n"
        #     "Outputting **STOP** without finding the target forfeits the mission. Only do so when the situation is ABSOLUTELY hopeless and you have tried EVERYTHING. When you do so, you MUST explain your situation.\n"
        #     "Avoid colliding/sliding along walls or objects. If you have been trying to move forward but the observations don't change, you have collided.\n"
        # )
    def _create_video_base64(self, frames: list) -> str:
        """
        Stitches a list of numpy frames into an in-memory MP4 and returns the base64 string.
        Corrects for H.264 requirements (even dimensions) and pixel format (yuv420p).
        """
        if not frames:
            return ""
            
        # 1. Determine Target Dimensions (Must be divisible by 2 for libx264)
        h, w = frames[0].shape[:2]
        target_h = h if h % 2 == 0 else h - 1
        target_w = w if w % 2 == 0 else w - 1
        
        # 2. Resize all frames to uniform, even dimensions
        resized_frames = []
        for f in frames:
            # Check if resize is needed (either for uniformity or parity)
            if f.shape[:2] != (target_h, target_w):
                img = Image.fromarray(f).resize((target_w, target_h))
                resized_frames.append(np.array(img))
            else:
                resized_frames.append(f)

        # 3. Write video to in-memory buffer with strict settings
        with io.BytesIO() as video_buffer:
            # 'pixelformat="yuv420p"' is crucial for compatibility with vLLM/OpenAI decoders
            # 'codec="libx264"' ensures standard encoding
            iio.imwrite(
                video_buffer, 
                resized_frames, 
                extension='.mp4', 
                fps=2, 
                codec='libx264',
                pixelformat='yuv420p',  
                format_hint=".mp4"
            )
            video_bytes = video_buffer.getvalue()
            
        return base64.b64encode(video_bytes).decode('utf-8')
    def _encode_image(self, rgb_array: np.ndarray) -> str:
        if rgb_array.dtype != np.uint8:
            rgb_array = (rgb_array * 255).astype(np.uint8)
        image = Image.fromarray(rgb_array)
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    def reset(self):
        self.rgb_history = []
        self.action_history = []
        self.reasoning_history = []
        self.messages = []
        self.i=0
    
    def step(self, obs: dict) -> int:
        # 1. Extract Goal
        goal_id = obs['objectgoal'][0]
        if hasattr(goal_id, 'item'):
            goal_id = goal_id.item()
        target_object = self.id_to_name_mapping.get(goal_id, "unknown object")

        # 2. Update History with Current Frame
        # Ensure frame is uint8
        rgb_image = obs['rgb']
        if rgb_image.dtype != np.uint8:
            rgb_image = (rgb_image * 255).astype(np.uint8)
            
        self.rgb_history.append(rgb_image)
        if self.i==0:
            self.messages.append(
            {
                "role":"user",
                "content":[
                    {
                    "type":"text",
                    "text": self.build_system_prompt(target_object)
                    }
                   
                ]
            }
            )
        self.messages.append({"role": "user", "content": [
            {
                "type": "text",
                "text": f"observation {self.i}:"
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{self._encode_image(rgb_image)}"},
            },
            {
                "type": "text",
                "text": f"action {self.i}:"
            },
        ]})

        # try:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages,
            max_tokens=16384, 
            temperature=1.2 # Lower temp is usually better for nav/actions
        )
        
        full_response_text = response.choices[0].message.content
        self.reasoning_history.append(full_response_text)
        matches = re.findall(r"\*\*([a-zA-Z_]+)\*\*", full_response_text)
        
        if matches:
            # print(f"Reasoning: {full_response_text}")
            action_str = matches[-1].strip().upper()
        else:
            print(f"Warning: No bolded action found. Raw response:\n{full_response_text[:100]}...")
            action_str = full_response_text.strip().upper()

        action_idx = self.action_map.get(action_str)
        if action_idx is None:
            return self.action_map["STOP"]
        self.action_history.append(action_str)
        self.messages.append(
        {
        "role":"assistant",
        "content":[
            {
                "type":"text",
                "text":f"**{action_str}**"
            }
        ]
        }
        )
        self.i+=1
        return action_idx

        # except Exception as e:
        #     print(f"API Error: {e}")
        #     return self.action_map["STOP"]

import imageio
from tqdm import tqdm
from pathlib import Path
def run_navigation_episode(env, agent, video_path="navigation.mp4", max_steps=500, fps=10):
    import time
    """
    Runs one episode, saving the video incrementally.
    
    Args:
        env: The Gymnasium environment (must be initialized with render_mode='rgb_array')
        agent: The OpenAINavAgent instance
        video_path: Where to save the video file
        max_steps: Safety limit for the loop
        fps: Frames per second for the output video
    """
    
    # 1. Initialize the Video Writer
    # This opens the file stream; frames are written one by one.

    # 2. Reset Environment
    obs, info = env.reset()
    scene = env.unwrapped.current_episode().scene_id.split('/')[-1].split('.')[0]
    eid = getattr(env.unwrapped.current_episode(), 'episode_id', 'Unknown ID')
    video_path =  video_path+'_'+scene+'_'+eid+'.mp4'
    if Path(video_path).exists():
        print(f"video already exists: {video_path}")
        raise('video exists')
    writer = imageio.get_writer(video_path, fps=fps)
    
    agent.reset()
    goal_id = obs['objectgoal'][0]
    # Handle numpy scalars or standard ints
    if hasattr(goal_id, 'item'):
        goal_id = goal_id.item()
        
    target_object = agent.id_to_name_mapping.get(goal_id, "unknown object")
    print(f"SEARCHING FOR: {target_object}")
    # 3. Initialize Progress Bar
    # We use a context manager (with statement) to ensure it closes cleanly
    obs_history = [obs]
    info_history = [info]
    t0 = time.time()
    with tqdm(total=max_steps, desc="Navigating", unit="step") as pbar:
        
        step_count = 0
        done = False
        truncated = False
        frame = None
        try:
            while not (done or truncated) and step_count < max_steps:
                
                # --- A. Render & Write Frame ---
                # We render *before* the action to capture the state the agent 'sees'
                # frame = obs['rgb']#
                # frame = env.render()
                
                # specific check to ensure render setup is correct
                if frame is None:
                    pass
                    #raise ValueError("env.render() returned None. Did you set render_mode='rgb_array'?")
                else:
                    writer.append_data(frame) # Writes directly to disk buffer
                vis = env.render()
                image = Image.fromarray(vis, 'RGB')

                # Save the image object to a PNG file
                image.save('saved_image.png')
                
                
                # --- B. Agent Decision ---
                action = agent.step(obs)
                
                # --- C. Environment Step ---
                obs, reward, done, truncated, info = env.step(action)
                obs_history.append(obs)
                info_history.append(info)
                frame = env.render()
                # --- D. Update Loop State ---
                step_count += 1
                pbar.update(1)
                
                # Optional: Update description with current status
                pbar.set_postfix({"Action": action, "Done": done})
            if done:
                print(info)
            dt = time.time()-t0
        except KeyboardInterrupt:
            print("\nEpisode interrupted by user. Saving current video...")
            
        except Exception as e:
            print(f"\nError occurred: {e}")
            import traceback
            traceback.print_exc()
            raise e
            
        finally:
            # 4. Cleanup
            # Crucial: Close the writer to finalize the video file header
            writer.close()
            print(f"\nEpisode finished. Video saved to {video_path}")
            return obs_history,info_history,dt,scene,eid

API = "http://localhost:8172/v1"
MODEL_NAME ='text_adapted_model'# 'Qwen3-VL-2B-Instruct_checkpoint-600_merged'#'Qwen/Qwen3-VL-32B-Instruct-fp8'
API_KEY =""
PROJECT_PATH = 'text_adapted_model_benchmarking'
import os
video_header=PROJECT_PATH+'/videos/'
report_header = PROJECT_PATH+'/reports/'
os.makedirs(video_header,exist_ok=True)
os.makedirs(report_header,exist_ok=True)
os.makedirs

env=make_env()

n=300
import json
import time
for i in range(2000):
    with open(PROJECT_PATH+'/results.jsonl','a') as results_f:
        agent = OpenAINavAgent(max_history=n,model_name=MODEL_NAME,api_key=API_KEY,api_base_url=API,mode='convo')
        try:
            obsh,infoh,dt,scene,eid =run_navigation_episode(env, agent,max_steps=n,fps=4,video_path=video_header)

            # Usage Example within your loop:
            # obs_hist, info_hist = run_navigation_episode(env, agent, ...)
            html = make_detailed_episode_html(
                agent, 
                obsh, 
                infoh, 
                env.unwrapped.current_episode(), 
            )
            # scene = env.unwrapped.current_episode().scene_id.split('/')[-1].split('.')[0]
            filename = report_header+'_'+scene+'_'+eid+'.html'
            # print(filename)
            # --- 4. Write to File ---
            with open(filename, "w", encoding="utf-8") as f:
                f.write(html)

            result_keys = ['success','spl','soft_spl']
            goal_id = obsh[0]['objectgoal'][0]
            if hasattr(goal_id, 'item'):
                goal_id = goal_id.item()
            target_object = agent.id_to_name_mapping.get(goal_id, "unknown object")



            result_dict = {'episode_id':eid,'scene_id':scene,'goal':target_object,'n_steps':len(agent.action_history)}
            for k in result_keys:
                result_dict[k]=infoh[-1][k]
            result_dict['wall_clock']=dt
            result_dict['action_history']=agent.action_history
            results_f.write(json.dumps(result_dict)+'\n')
        except Exception as e:
            print(e)
            print("skipping")
