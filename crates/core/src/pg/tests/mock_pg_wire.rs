use super::*;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

fn write_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
    let mut frame = Vec::with_capacity(5 + body.len());
    frame.push(tag);
    frame.extend_from_slice(&((body.len() + 4) as i32).to_be_bytes());
    frame.extend_from_slice(body);
    stream.write_all(&frame).unwrap();
}

fn send_row_description(stream: &mut TcpStream, cols: &[(&str, u32, i16)]) {
    let mut body = Vec::new();
    body.extend_from_slice(&(cols.len() as i16).to_be_bytes());
    for &(name, oid, typlen) in cols {
        body.extend_from_slice(name.as_bytes());
        body.push(0);
        body.extend_from_slice(&0_i32.to_be_bytes()); // table oid
        body.extend_from_slice(&0_i16.to_be_bytes()); // col attr
        body.extend_from_slice(&oid.to_be_bytes()); // type oid
        body.extend_from_slice(&typlen.to_be_bytes()); // type size
        body.extend_from_slice(&(-1_i32).to_be_bytes()); // type modifier
        body.extend_from_slice(&0_i16.to_be_bytes()); // format = text in metadata
    }
    write_msg(stream, b'T', &body);
}

fn handle_mock_pg_session(
    mut stream: TcpStream,
    edge_copy_data: Vec<u8>,
    vec_copy_data: Vec<u8>,
    received_copy_in: Arc<Mutex<Vec<Vec<u8>>>>,
) {
    // Read initial StartupMessage (4-byte len + protocol 3.0 payload):
    let mut len_buf = [0_u8; 4];
    if stream.read_exact(&mut len_buf).is_err() {
        return;
    }
    let startup_len = i32::from_be_bytes(len_buf) as usize;
    let mut startup_body = vec![0_u8; startup_len - 4];
    stream.read_exact(&mut startup_body).unwrap();
    // If SSLRequest (80877103), decline with 'N' and read real StartupMessage:
    if startup_len == 8 && startup_body == [0x04, 0xd2, 0x16, 0x2f] {
        stream.write_all(b"N").unwrap();
        stream.read_exact(&mut len_buf).unwrap();
        let real_len = i32::from_be_bytes(len_buf) as usize;
        startup_body.resize(real_len - 4, 0);
        stream.read_exact(&mut startup_body).unwrap();
    }

    // AuthenticationOk ('R', 0), ParameterStatus ('S'), ReadyForQuery ('Z', 'I'):
    write_msg(&mut stream, b'R', &0_i32.to_be_bytes());
    let mut param = Vec::new();
    param.extend_from_slice(b"client_encoding\0UTF8\0");
    write_msg(&mut stream, b'S', &param);
    write_msg(&mut stream, b'Z', b"I");
    stream.flush().unwrap();

    let mut last_parsed_sql = String::new();
    let mut tx_state = b'I';

    loop {
        let mut tag = [0_u8; 1];
        if stream.read_exact(&mut tag).is_err() {
            break;
        }
        stream.read_exact(&mut len_buf).unwrap();
        let mlen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
        let mut payload = vec![0_u8; mlen];
        if mlen > 0 {
            stream.read_exact(&mut payload).unwrap();
        }

        match tag[0] {
            b'X' => break,
            b'Q' => {
                let sql = String::from_utf8_lossy(&payload)
                    .trim_end_matches('\0')
                    .to_string();
                let upper = sql.to_ascii_uppercase();
                if upper.starts_with("BEGIN") || upper.starts_with("START TRANSACTION") {
                    tx_state = b'T';
                    write_msg(&mut stream, b'C', b"BEGIN\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                } else if upper.starts_with("COMMIT") {
                    tx_state = b'I';
                    write_msg(&mut stream, b'C', b"COMMIT\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                } else if upper.starts_with("ROLLBACK") {
                    tx_state = b'I';
                    write_msg(&mut stream, b'C', b"ROLLBACK\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                } else if upper.starts_with("COPY ") && upper.contains("TO STDOUT") {
                    let data = if sql.contains("pg_embeddings") {
                        &vec_copy_data
                    } else {
                        &edge_copy_data
                    };
                    let ncols: i16 = if sql.contains("pg_embeddings") { 2 } else { 3 };
                    let mut hdr = vec![1_u8]; // overall binary
                    hdr.extend_from_slice(&ncols.to_be_bytes());
                    for _ in 0..ncols {
                        hdr.extend_from_slice(&1_i16.to_be_bytes());
                    }
                    write_msg(&mut stream, b'H', &hdr); // CopyOutResponse
                    write_msg(&mut stream, b'd', data); // CopyData
                    write_msg(&mut stream, b'c', &[]); // CopyDone
                    write_msg(&mut stream, b'C', b"COPY 2\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                } else if upper.starts_with("COPY ") && upper.contains("FROM STDIN") {
                    let ncols: i16 = if sql.contains("out_edges") { 3 } else { 2 };
                    let mut hdr = vec![1_u8];
                    hdr.extend_from_slice(&ncols.to_be_bytes());
                    for _ in 0..ncols {
                        hdr.extend_from_slice(&1_i16.to_be_bytes());
                    }
                    write_msg(&mut stream, b'G', &hdr); // CopyInResponse
                    stream.flush().unwrap();

                    let mut copy_in_buf = Vec::new();
                    loop {
                        let mut ctag = [0_u8; 1];
                        stream.read_exact(&mut ctag).unwrap();
                        stream.read_exact(&mut len_buf).unwrap();
                        let clen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
                        let mut cbody = vec![0_u8; clen];
                        if clen > 0 {
                            stream.read_exact(&mut cbody).unwrap();
                        }
                        if ctag[0] == b'd' {
                            copy_in_buf.extend_from_slice(&cbody);
                        } else if ctag[0] == b'c' {
                            break;
                        }
                    }
                    received_copy_in.lock().unwrap().push(copy_in_buf);
                    write_msg(&mut stream, b'C', b"COPY 2\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                } else {
                    write_msg(&mut stream, b'C', b"OK\0");
                    write_msg(&mut stream, b'Z', &[tx_state]);
                }
                stream.flush().unwrap();
            }
            b'P' => {
                // Parse: stmt_name\0 query\0 num_params(i16) ...
                let first_nul = payload.iter().position(|&b| b == 0).unwrap_or(0);
                let rest = &payload[first_nul + 1..];
                let second_nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                last_parsed_sql = String::from_utf8_lossy(&rest[..second_nul]).to_string();
                write_msg(&mut stream, b'1', &[]); // ParseComplete
            }
            b'D' => {
                // Describe statement ('S') or portal ('P'):
                if payload.first() == Some(&b'S') {
                    write_msg(&mut stream, b't', &0_i16.to_be_bytes()); // ParameterDescription (0 params)
                }
                if last_parsed_sql
                    .trim_start()
                    .to_ascii_uppercase()
                    .starts_with("COPY ")
                {
                    write_msg(&mut stream, b'n', &[]); // NoData for COPY statements
                } else if last_parsed_sql.contains("pg_embeddings") {
                    // OID 20 = INT8, OID 1021 = FLOAT4ARRAY (standard built-in OID so rust-postgres doesn't query pg_type!)
                    send_row_description(
                        &mut stream,
                        &[("doc_id", 20, 8), ("embedding", 1021, -1)],
                    );
                } else if last_parsed_sql.contains("out_scores") {
                    send_row_description(&mut stream, &[("doc_id", 20, 8), ("score", 700, 4)]);
                } else if last_parsed_sql.contains("out_labels") {
                    send_row_description(&mut stream, &[("doc_id", 20, 8), ("community", 23, 4)]);
                } else {
                    send_row_description(
                        &mut stream,
                        &[("src", 20, 8), ("dst", 20, 8), ("weight", 700, 4)],
                    );
                }
            }
            b'B' => write_msg(&mut stream, b'2', &[]), // BindComplete
            b'E' => {
                let upper = last_parsed_sql.trim_start().to_ascii_uppercase();
                if upper.starts_with("COPY ") && upper.contains("TO STDOUT") {
                    let data = if last_parsed_sql.contains("pg_embeddings") {
                        &vec_copy_data
                    } else {
                        &edge_copy_data
                    };
                    let ncols: i16 = if last_parsed_sql.contains("pg_embeddings") {
                        2
                    } else {
                        3
                    };
                    let mut hdr = vec![1_u8];
                    hdr.extend_from_slice(&ncols.to_be_bytes());
                    for _ in 0..ncols {
                        hdr.extend_from_slice(&1_i16.to_be_bytes());
                    }
                    write_msg(&mut stream, b'H', &hdr);
                    write_msg(&mut stream, b'd', data);
                    write_msg(&mut stream, b'c', &[]);
                    write_msg(&mut stream, b'C', b"COPY 2\0");
                } else if upper.starts_with("COPY ") && upper.contains("FROM STDIN") {
                    let ncols: i16 = if last_parsed_sql.contains("out_edges") {
                        3
                    } else {
                        2
                    };
                    let mut hdr = vec![1_u8];
                    hdr.extend_from_slice(&ncols.to_be_bytes());
                    for _ in 0..ncols {
                        hdr.extend_from_slice(&1_i16.to_be_bytes());
                    }
                    write_msg(&mut stream, b'G', &hdr);
                    stream.flush().unwrap();

                    let mut copy_in_buf = Vec::new();
                    loop {
                        let mut ctag = [0_u8; 1];
                        stream.read_exact(&mut ctag).unwrap();
                        stream.read_exact(&mut len_buf).unwrap();
                        let clen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
                        let mut cbody = vec![0_u8; clen];
                        if clen > 0 {
                            stream.read_exact(&mut cbody).unwrap();
                        }
                        match ctag[0] {
                            b'd' => copy_in_buf.extend_from_slice(&cbody),
                            b'c' => break,
                            _ => {}
                        }
                    }
                    received_copy_in.lock().unwrap().push(copy_in_buf);
                    write_msg(&mut stream, b'C', b"COPY 2\0");
                } else {
                    write_msg(&mut stream, b'C', b"SELECT 0\0");
                }
            }
            b'C' => write_msg(&mut stream, b'3', &[]), // CloseComplete
            b'S' => {
                write_msg(&mut stream, b'Z', &[tx_state]);
                stream.flush().unwrap();
            }
            b'H' => stream.flush().unwrap(),
            _ => {}
        }
    }
}

#[test]
fn live_tcp_postgres_binary_copy_import_scan_vectors_and_export() {
    let mut edge_copy = Vec::new();
    write_pg_binary_header(&mut edge_copy).unwrap();
    for (u, v, w) in [(101_i64, 102_i64, 1.5_f32), (102_i64, 103_i64, 0.75_f32)] {
        edge_copy.extend_from_slice(&3_i16.to_be_bytes());
        push_pg_field(&mut edge_copy, Some(&u.to_be_bytes()));
        push_pg_field(&mut edge_copy, Some(&v.to_be_bytes()));
        push_pg_field(&mut edge_copy, Some(&w.to_be_bytes()));
    }
    write_pg_binary_trailer(&mut edge_copy).unwrap();

    let mut vec_copy = Vec::new();
    write_pg_binary_header(&mut vec_copy).unwrap();
    for (id, arr) in [
        (101_i64, [1.0_f32, 0.0]),
        (102_i64, [0.96_f32, 0.28]),
        (103_i64, [0.0_f32, 1.0]),
    ] {
        vec_copy.extend_from_slice(&2_i16.to_be_bytes());
        push_pg_field(&mut vec_copy, Some(&id.to_be_bytes()));
        let ab = build_float4_array_bytes(&arr);
        push_pg_field(&mut vec_copy, Some(&ab));
    }
    write_pg_binary_trailer(&mut vec_copy).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let received = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
    let recv_clone = Arc::clone(&received);

    let server = thread::spawn(move || {
        // Serve 6 sequential client connections:
        for _ in 0..6 {
            if let Ok((sock, _)) = listener.accept() {
                handle_mock_pg_session(
                    sock,
                    edge_copy.clone(),
                    vec_copy.clone(),
                    Arc::clone(&recv_clone),
                );
            }
        }
    });

    let dsn = format!(
        "host=127.0.0.1 port={} user=tg dbname=graph sslmode=disable",
        port
    );

    let StagedGraph::Resident(csr) = read_pg_graph(
        &dsn,
        "SELECT src, dst, weight FROM tenant_edges WHERE tenant_id = 't1'",
        &PgEdgeOpts::new(),
        |_| Ok(EdgeLayout::Resident),
    )
    .unwrap() else {
        panic!("expected resident")
    };
    assert_eq!(csr.num_nodes, 3);
    assert_eq!(csr.num_edges(), 2);
    assert_eq!(
        csr.node_names.as_deref(),
        Some(&["101".to_string(), "102".to_string(), "103".to_string()][..])
    );

    let scan_dir = std::env::temp_dir().join(format!("tg_pg_live_scan_{}", port));
    let StagedGraph::Catalog(cat) = read_pg_graph(
        &dsn,
        "SELECT src, dst, weight FROM tenant_edges",
        &PgEdgeOpts::new().with_cache_dir(&scan_dir),
        |_| Ok(EdgeLayout::Buckets),
    )
    .unwrap() else {
        panic!("expected catalog")
    };
    assert_eq!(cat.num_nodes, 3);
    assert_eq!(cat.num_edges, 2);

    // 3. Live `load_vectors_pg`:
    let vecs = load_vectors_pg(
        &dsn,
        "SELECT doc_id, embedding FROM pg_embeddings WHERE tenant_id = 't1'",
    )
    .unwrap();
    assert_eq!(vecs.num_nodes, 3);
    assert_eq!(vecs.dim, 2);

    // 4. Live `export_graph_pg`, `export_node_scores_pg`, and `export_node_labels_pg`:
    assert_eq!(
        export_graph_pg(&csr, &dsn, "out_edges (src, dst, weight)").unwrap(),
        2
    );
    assert_eq!(
        export_node_scores_pg(
            3,
            csr.node_names.as_deref(),
            &[0.5, 0.3, 0.2],
            &dsn,
            "out_scores (doc_id, score)",
        )
        .unwrap(),
        3
    );
    assert_eq!(
        export_node_labels_pg(
            3,
            csr.node_names.as_deref(),
            &[0, 0, 1],
            &dsn,
            "out_labels (doc_id, community)",
        )
        .unwrap(),
        3
    );

    let _ = fs::remove_dir_all(&scan_dir);
    server.join().unwrap();

    let captured = received.lock().unwrap();
    assert_eq!(captured.len(), 3);
    for stream_bytes in captured.iter() {
        assert!(stream_bytes.starts_with(PG_COPY_BINARY_SIGNATURE));
    }
}
