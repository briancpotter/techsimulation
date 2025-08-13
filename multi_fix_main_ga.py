# Digital Circuit Evolution with Genetic Algorithm (Multi-Output Fix + GA + Bitwise)
import time
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from config import *
from datetime import datetime
from target_functions import TARGET_FUNCTIONS, get_io_distribution
from typing import Dict, Tuple, Optional, Set

# Import from new modules
from circuit import (
    TechnologyPool, 
    calculate_circuit_cost, mutate_circuit, generate_random_circuit,
    can_replace_technology, replace_technology_in_pool, is_technology_used
)
from bitset_ops import (
    BITSET_CACHE, preprocess_truth_tables_to_bitsets,
    evaluate_circuit_progressive_bitwise
)

# Cost cache with invalidation
COST_CACHE = {}  # tech_id -> cost

# Batched logging system
LOG_BATCH = []  # List of (tech_filename, func_name, circuit, generation, match_percentage)


def invalidate_cost_cache(tech_id: Optional[int] = None) -> None:
    """Invalidate cost cache for specific tech_id or all if None"""
    global COST_CACHE
    if tech_id is None:
        COST_CACHE.clear()
    else:
        COST_CACHE.pop(tech_id, None)


def update_technology_costs(tech_pool: TechnologyPool, updated_tech_id: int) -> None:
    """Update costs of all technologies that might use the updated technology"""
    # Invalidate cost cache for all technologies since dependencies may have changed
    invalidate_cost_cache()
    for tech_id, circuit in tech_pool.technologies.items():
        if tech_id != updated_tech_id:
            circuit.cost = calculate_circuit_cost(circuit, tech_pool)


def initialize_logs() -> Tuple[str, str]:
    """Initialize log files for tracking evolution progress"""
    timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename: str = f"evolution_log_{timestamp}.csv"
    tech_filename: str = f"target_functions_log_{timestamp}.txt"
    
    # Create CSV header with all target functions
    csv_header = ['generation', 'tech_pool_size', 'archived_pool_size']
    csv_header.extend(sorted(TARGET_FUNCTIONS.keys()))
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
    
    return csv_filename, tech_filename


def write_tech_log_header(tech_filename: str) -> None:
    """Write gate encoding scheme at the top of tech log file"""
    with open(tech_filename, 'w') as f:
        f.write("GATE INTEGER ENCODING SCHEME\n")
        f.write("===========================\n\n")
        f.write("Primitive Gates:\n")
        for gate_id, gate_info in PRIMITIVES.items():
            f.write(f"  {gate_id}: {gate_info['name']} ({gate_info['inputs']} inputs, {gate_info['outputs']} outputs)\n")
        f.write("\nTechnology IDs:\n")
        f.write("  Tech IDs start from 1 and increment for each new technology added to the pool\n")
        f.write("\n" + "="*60 + "\n\n")


def log_generation_data(csv_filename: str, generation: int, tech_pool: TechnologyPool) -> None:
    """Log current generation data to CSV file"""
    row_data = [generation, len(tech_pool.technologies), len(tech_pool.archived)]
    
    # For each target function, find the best matching tech and its cost
    for func_name in sorted(TARGET_FUNCTIONS.keys()):
        cost = ''
        if func_name in tech_pool.best_matches:
            _, tech_id = tech_pool.best_matches[func_name]
            if tech_id and tech_id in tech_pool.technologies:
                cost = tech_pool.technologies[tech_id].cost
        row_data.append(cost)
    
    with open(csv_filename, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row_data)


def append_technology_to_log_batch(tech_filename, func_name, circuit, generation, match_percentage):
    """Add a new technology to the log batch for later writing"""
    global LOG_BATCH
    LOG_BATCH.append((tech_filename, func_name, circuit, generation, match_percentage))


def flush_log_batch():
    """Write all batched log entries to files"""
    global LOG_BATCH
    if not LOG_BATCH:
        return
    
    # Group by filename for efficient writing
    file_entries = {}
    for tech_filename, func_name, circuit, generation, match_percentage in LOG_BATCH:
        if tech_filename not in file_entries:
            file_entries[tech_filename] = []
        
        # Convert truth_table to dict only when logging
        truth_table_dict = circuit.get_truth_table_dict()
        
        file_entries[tech_filename].append((func_name, circuit, generation, match_percentage, truth_table_dict))
    
    # Write to each file
    for tech_filename, entries in file_entries.items():
        with open(tech_filename, 'a') as f:
            for func_name, circuit, generation, match_percentage, truth_table_dict in entries:
                f.write(f"NEW TECHNOLOGY: {func_name} (Gen {generation})\n")
                f.write(f"  Tech ID: {circuit.tech_id}\n")
                f.write(f"  Cost: {circuit.cost}\n")
                f.write(f"  Match: {match_percentage * 100:.1f}%\n")
                f.write(f"  Inputs: {circuit.num_inputs}, Outputs: {circuit.num_outputs}\n")
                f.write(f"  Genome: {circuit.genome}\n")
                if truth_table_dict:
                    f.write(f"  Truth Table: {truth_table_dict}\n")
                f.write("\n")
    
    # Clear the batch
    LOG_BATCH.clear()


def append_technology_to_log(tech_filename, func_name, circuit, generation, match_percentage, print_new_tech=False):
    """Add a new technology to log - print immediately, batch file writing"""
    # Print immediately for real-time feedback (can be disabled for mutations which have their own printing)
    if print_new_tech and match_percentage >= MATCH_THRESHOLD:
        print(f"📈 NEW TECH: {func_name} {match_percentage*100:.1f}% match (Tech #{circuit.tech_id}, Cost: {circuit.cost})")
    
    # Batch the file writing
    append_technology_to_log_batch(tech_filename, func_name, circuit, generation, match_percentage)


def log_final_target_functions(tech_filename, tech_pool):
    """Log complete history of all target function technologies"""
    with open(tech_filename, 'a') as f:
        f.write("\n" + "="*60 + "\n")
        f.write("COMPLETE TECHNOLOGY HISTORY BY TARGET FUNCTION\n")
        f.write("="*60 + "\n\n")
        
        for func_name in sorted(TARGET_FUNCTIONS.keys()):
            f.write(f"Function: {func_name}\n")
            f.write("-" * 40 + "\n")
            
            if func_name in tech_pool.function_history:
                history = tech_pool.function_history[func_name]
                f.write(f"Total technologies developed: {len(history)}\n\n")
                
                for tech_id, cost, gen, match_pct in history:
                    f.write(f"  Tech ID: {tech_id} (Gen {gen})\n")
                    f.write(f"    Cost: {cost}\n")
                    f.write(f"    Match: {match_pct * 100:.1f}%\n")
                    
                    # Get the circuit if it's still available
                    if tech_id in tech_pool.technologies:
                        circuit = tech_pool.technologies[tech_id]
                        f.write(f"    Status: Active\n")
                        f.write(f"    Genome: {circuit.genome}\n")
                    elif tech_id in tech_pool.archived:
                        circuit = tech_pool.archived[tech_id]
                        f.write(f"    Status: Archived\n")
                        f.write(f"    Genome: {circuit.genome}\n")
                    else:
                        f.write(f"    Status: Replaced\n")
                    f.write("\n")
                
                # Show current best
                if func_name in tech_pool.best_matches:
                    match_percentage, best_tech_id = tech_pool.best_matches[func_name]
                    f.write(f"  Current best: Tech ID {best_tech_id} (Cost: ")
                    if best_tech_id in tech_pool.technologies:
                        f.write(f"{tech_pool.technologies[best_tech_id].cost}")
                    f.write(f", Match: {match_percentage * 100:.1f}%)\n")
            else:
                f.write("  No technologies developed\n")
            f.write("\n")


def generate_candidate_circuit_worker(args):
    """Worker function for multiprocessing that takes serialized arguments"""
    tech_pool, io_distribution, bitset_cache = args
    return generate_candidate_circuit(tech_pool, io_distribution, bitset_cache)


def generate_candidate_circuit(tech_pool: TechnologyPool, io_distribution: Dict[Tuple[int, int], float], bitset_cache: Dict):
    circuit = generate_random_circuit(tech_pool, io_distribution)
    
    # Use progressive evaluation to find best match
    best_match_func = None
    best_match_percentage = 0.0
    best_truth_table = None
    
    # Use IO mapping for efficient lookup
    io_key = (circuit.num_inputs, circuit.num_outputs)
    compatible_functions = bitset_cache['io_mapping'].get(io_key, [])
    
    # Test against compatible target functions with bitwise lazy evaluation
    for func_name in compatible_functions:
        match_percentage, truth_table = evaluate_circuit_progressive_bitwise(
            circuit, func_name, tech_pool, LAZY_EVAL_SAMPLES, bitset_cache
        )
        
        if match_percentage > best_match_percentage:
            best_match_percentage = match_percentage
            best_match_func = func_name
            best_truth_table = truth_table

    if best_match_func and best_match_percentage >= MATCH_THRESHOLD and best_truth_table is not None:
        circuit.truth_table = best_truth_table  # Keep for compatibility
        circuit.cost = calculate_circuit_cost(circuit, tech_pool)
        circuit.best_match_func = best_match_func
        circuit.best_match_percentage = best_match_percentage
        return circuit, best_match_func, best_match_percentage, best_truth_table

    return None, None, 0.0, None


def main(num_generations: int = GENERATIONS) -> None:
    print("Starting Digital Circuit Evolution with Genetic Algorithm (Multi-Output Fix + GA + Bitwise)")
    print(f"Target functions: {len(TARGET_FUNCTIONS)}")
    print(f"Generations: {num_generations}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Mutation enabled: {ENABLE_MUTATION}")
    if ENABLE_MUTATION:
        print(f"Mutation connections: {MUTATION_CONNECTIONS}")
    print(f"Log interval: {LOG_INTERVAL}")
    print("-" * 50)
    
    # Preprocess truth tables to bitsets for fast evaluation
    print("Preprocessing truth tables to bitsets...")
    preprocess_truth_tables_to_bitsets()
    print(f"Preprocessed {len(BITSET_CACHE['target_functions'])} target functions and {len(BITSET_CACHE['primitives'])} primitives")
    print("-" * 50)
    
    # Initialize
    tech_pool: TechnologyPool = TechnologyPool()
    io_distribution: Dict[Tuple[int, int], float] = get_io_distribution()
    start_time: float = time.time()
    
    # Initialize logging
    csv_filename: str
    tech_filename: str
    csv_filename, tech_filename = initialize_logs()
    write_tech_log_header(tech_filename)
    print(f"Logging to: {csv_filename} and {tech_filename}")
    
    matched_functions: Set[str] = set()
    
    with ProcessPoolExecutor(max_workers=16) as pool:
        for generation in range(num_generations):
            # Create argument tuples for each worker process
            args_list = [(tech_pool, io_distribution, BITSET_CACHE) for _ in range(BATCH_SIZE)]
            results = [pool.submit(generate_candidate_circuit_worker, args) for args in args_list]

            for future in as_completed(results):
                circuit, best_match_func, best_match_percentage, _ = future.result()
                if circuit is None:
                    continue

                if not best_match_func or best_match_percentage < MATCH_THRESHOLD:
                    continue
                    
                current_best = tech_pool.best_matches.get(best_match_func, (0.0, None))
                current_percentage, current_tech_id = current_best
                
                should_add = False
                should_replace = False
                
                if best_match_percentage > current_percentage:
                    should_add = True
                    should_replace = current_tech_id is not None
                elif best_match_percentage == current_percentage and current_tech_id is not None:
                    current_circuit = tech_pool.technologies[current_tech_id]
                    if circuit.cost < current_circuit.cost:
                        should_add = True
                        should_replace = True
                elif current_tech_id is None:
                    should_add = True

                if not should_add:
                    continue
                
                # Add to tech pool
                circuit.tech_id = tech_pool.next_id
                tech_pool.technologies[circuit.tech_id] = circuit
                tech_pool.best_matches[best_match_func] = (best_match_percentage, circuit.tech_id)
                tech_pool.next_id += 1
                
                # Track technology history
                if best_match_func not in tech_pool.function_history:
                    tech_pool.function_history[best_match_func] = []
                tech_pool.function_history[best_match_func].append((circuit.tech_id, circuit.cost, generation, best_match_percentage))
                
                # Log new technology to file
                append_technology_to_log(tech_filename, best_match_func, circuit, generation, best_match_percentage)
                
                # Check for 100% match and print only those
                if best_match_percentage == 1.0 and best_match_func not in matched_functions:
                    print(f"🎯 NEW 100% MATCH! Function: {best_match_func} (Tech #{circuit.tech_id})")
                    matched_functions.add(best_match_func)
                
                # Handle replacement
                if should_replace and current_tech_id is not None:
                    old_circuit = tech_pool.technologies[current_tech_id]
                    
                    # Try to replace old technology in all circuits that use it
                    if can_replace_technology(current_tech_id, circuit.tech_id, tech_pool):
                        # This replaces the technology in all dependent circuits
                        replace_technology_in_pool(current_tech_id, circuit.tech_id, tech_pool)
                        
                        # Now check again if the old technology is still used
                        # (it might still be used if replacement wasn't beneficial in some circuits)
                        if not is_technology_used(current_tech_id, tech_pool):
                            tech_pool.archived[current_tech_id] = old_circuit
                            del tech_pool.technologies[current_tech_id]
                    # If can_replace_technology returns false, the old technology stays in the pool
                    # because at least one circuit still needs it
            
            # Mutation phase - mutate all technologies below 100% match
            if ENABLE_MUTATION and len(tech_pool.technologies) > 0:
                mutated_circuits = []
                
                # Find all technologies below 100% match
                for func_name, (match_percentage, tech_id) in tech_pool.best_matches.items():
                    if tech_id and tech_id in tech_pool.technologies and match_percentage < 1.0:
                        original_circuit = tech_pool.technologies[tech_id]
                        
                        # Check if circuit can be mutated (all referenced technologies must exist)
                        from circuit import parse_genome
                        parsed_data = parse_genome(original_circuit, tech_pool)
                        can_mutate = True
                        for ref_tech_id in parsed_data['tech_ids_used']:
                            if ref_tech_id not in PRIMITIVES and ref_tech_id not in tech_pool.technologies:
                                can_mutate = False
                                break
                        
                        if not can_mutate:
                            continue  # Skip this circuit as it references archived technologies
                        
                        # Generate mutated version
                        mutated_circuit = mutate_circuit(original_circuit, tech_pool, MUTATION_CONNECTIONS)
                        
                        # Evaluate mutated circuit using bitwise operations
                        match_percentage_mut, truth_table_mut = evaluate_circuit_progressive_bitwise(
                            mutated_circuit, func_name, tech_pool, LAZY_EVAL_SAMPLES, BITSET_CACHE
                        )
                        
                        # If mutation improved the circuit, prepare it for addition
                        if match_percentage_mut >= MATCH_THRESHOLD and truth_table_mut is not None:
                            mutated_circuit.truth_table = truth_table_mut
                            mutated_circuit.cost = calculate_circuit_cost(mutated_circuit, tech_pool)
                            mutated_circuit.best_match_func = func_name
                            mutated_circuit.best_match_percentage = match_percentage_mut
                            
                            # Check if it's better than current
                            if (match_percentage_mut > match_percentage or 
                                (match_percentage_mut == match_percentage and mutated_circuit.cost < original_circuit.cost)):
                                mutated_circuits.append(mutated_circuit)
                
                # Process successful mutations
                for circuit in mutated_circuits:
                    best_match_func = circuit.best_match_func
                    best_match_percentage = circuit.best_match_percentage
                    current_best = tech_pool.best_matches.get(best_match_func, (0.0, None))
                    current_percentage, current_tech_id = current_best
                    
                    # Add mutated circuit to tech pool
                    circuit.tech_id = tech_pool.next_id
                    tech_pool.technologies[circuit.tech_id] = circuit
                    tech_pool.best_matches[best_match_func] = (best_match_percentage, circuit.tech_id)
                    tech_pool.next_id += 1
                    
                    # Track technology history
                    if best_match_func not in tech_pool.function_history:
                        tech_pool.function_history[best_match_func] = []
                    tech_pool.function_history[best_match_func].append((circuit.tech_id, circuit.cost, generation, best_match_percentage))
                    
                    # Print mutation success immediately
                    print(f"✨ Mutation improved {best_match_func}: {current_percentage*100:.1f}% → {best_match_percentage*100:.1f}% (Tech #{circuit.tech_id}, Cost: {circuit.cost})")
                    
                    # Log new technology to file (without duplicate printing)
                    append_technology_to_log(tech_filename, best_match_func, circuit, generation, best_match_percentage, print_new_tech=False)
                    
                    # Check for 100% match
                    if best_match_percentage == 1.0 and best_match_func not in matched_functions:
                        print(f"🎯 NEW 100% MATCH via mutation! Function: {best_match_func} (Tech #{circuit.tech_id})")
                        matched_functions.add(best_match_func)
                    
                    # Handle replacement of old technology
                    if current_tech_id is not None and current_tech_id != circuit.tech_id:
                        old_circuit = tech_pool.technologies[current_tech_id]
                        
                        # Try to replace old technology in all circuits that use it
                        if can_replace_technology(current_tech_id, circuit.tech_id, tech_pool):
                            # This replaces the technology in all dependent circuits
                            replace_technology_in_pool(current_tech_id, circuit.tech_id, tech_pool)
                            
                            # Now check again if the old technology is still used
                            # (it might still be used if replacement wasn't beneficial in some circuits)
                            if not is_technology_used(current_tech_id, tech_pool):
                                tech_pool.archived[current_tech_id] = old_circuit
                                del tech_pool.technologies[current_tech_id]
                        # If can_replace_technology returns false, the old technology stays in the pool
                        # because at least one circuit still needs it
            
            # Update all technology costs
            for tech_id, circuit in tech_pool.technologies.items():
                circuit.cost = calculate_circuit_cost(circuit, tech_pool)
            
            # Log generation data at specified intervals
            if generation % LOG_INTERVAL == 0:
                log_generation_data(csv_filename, generation, tech_pool)
                # Flush log batch at same intervals as CSV logging
                flush_log_batch()
            
            # Print status
            if generation % TERMINAL_PRINT_INTERVAL == 0:
                runtime = time.time() - start_time
                matched_100_percent = len(matched_functions)
                print(f"Gen {generation:6d} | Tech Pool: {len(tech_pool.technologies):4d} | "
                    f"Archived: {len(tech_pool.archived):4d} | 100% Matches: {matched_100_percent:2d} | "
                    f"Runtime: {runtime:.1f}s")
    
    # Final logging
    log_generation_data(csv_filename, num_generations, tech_pool)
    # Flush any remaining log entries
    flush_log_batch()
    log_final_target_functions(tech_filename, tech_pool)
    
    # Final summary
    runtime = time.time() - start_time
    print("\n" + "=" * 60)
    print("EVOLUTION COMPLETE")
    print(f"Total runtime: {runtime:.2f} seconds")
    print(f"Final tech pool size: {len(tech_pool.technologies)}")
    print(f"Archived technologies: {len(tech_pool.archived)}")
    print(f"Functions with 100% match: {len(matched_functions)}")
    print("\nMatched functions:")
    for func_name in matched_functions:
        match_data = tech_pool.best_matches.get(func_name)
        if match_data:
            percentage, tech_id = match_data
            if tech_id in tech_pool.technologies:
                cost = tech_pool.technologies[tech_id].cost
            elif tech_id in tech_pool.archived:
                cost = tech_pool.archived[tech_id].cost
            else:
                cost = "Unknown"
            print(f"  {func_name}: {percentage*100:.1f}% (Tech #{tech_id}, Cost: {cost})")
    
    print(f"\nLogs saved to:")
    print(f"  - {csv_filename}")
    print(f"  - {tech_filename}")


if __name__ == "__main__":
    main()