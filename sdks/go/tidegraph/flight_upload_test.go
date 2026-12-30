package tidegraph

import (
	"context"
	"errors"
	"fmt"
	"io"
	"testing"

	"github.com/apache/arrow-go/v18/arrow/flight"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// The peer has already rejected the command. gRPC reports EOF on Send and
// makes the terminal status available only on Recv, until the context is canceled.
type rejectedUpload struct {
	flight.FlightService_DoPutClient
	ctx                     context.Context
	failAt, sends, receives int
	sendErr, recvErr        error
}

type rejectingClient struct {
	flight.Client
	upload *rejectedUpload
}

func (c rejectingClient) DoPut(ctx context.Context, _ ...grpc.CallOption) (flight.FlightService_DoPutClient, error) {
	c.upload.ctx = ctx
	return c.upload, nil
}

func (s *rejectedUpload) Send(*flight.FlightData) error {
	s.sends++
	if s.sends == s.failAt {
		return s.sendErr
	}
	return nil
}

func (s *rejectedUpload) Recv() (*flight.PutResult, error) {
	s.receives++
	if err := s.ctx.Err(); err != nil {
		return nil, err
	}
	return nil, s.recvErr
}

func TestFlightUploadPreservesRejectionBeforeCancel(t *testing.T) {
	denied := status.Error(codes.PermissionDenied, "read only")
	local := errors.New("local send failed")
	for _, tc := range []struct {
		name                   string
		failAt                 int
		sendErr, recvErr, want error
		receives               int
	}{
		{"schema", 1, io.EOF, denied, denied, 1},
		{"record", 2, fmt.Errorf("write: %w", io.EOF), denied, denied, 1},
		{"local failure", 2, local, denied, local, 0},
		{"no remote status", 2, io.EOF, io.EOF, io.EOF, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stream := &rejectedUpload{failAt: tc.failAt, sendErr: tc.sendErr, recvErr: tc.recvErr}
			client := &Client{client: rejectingClient{upload: stream}}
			_, err := client.PutEdges(context.Background(), "test", []Edge{{Src: 0, Dst: 1, Weight: 1}}, true, false)
			if !errors.Is(err, tc.want) || stream.receives != tc.receives || stream.sends != tc.failAt {
				t.Fatalf("err=%v sends=%d receives=%d, want %v sends=%d receives=%d", err, stream.sends, stream.receives, tc.want, tc.failAt, tc.receives)
			}
			if !errors.Is(stream.ctx.Err(), context.Canceled) {
				t.Fatal("upload context still live after returning")
			}
		})
	}
}
